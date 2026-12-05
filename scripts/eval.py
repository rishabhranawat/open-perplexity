#!/usr/bin/env python3
"""Parallel serverless GPU perplexity evaluation on Modal (`scripts/eval.py`).

Evaluates byte-normalized cross-entropy loss (`bits_per_byte` and `nats_per_byte`)
across configured LLMs concurrently on cloud GPUs:
  - `small` / `medium` (<=12B): NVIDIA L40S (48 GB VRAM)
  - `large` (26B–31B): NVIDIA A100-80GB (80 GB VRAM)

Usage:
  MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run modal run scripts/eval.py --buckets all
  MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run modal run --detach scripts/eval.py --buckets all
  MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run modal run scripts/eval.py --sync-only
"""

from __future__ import annotations

import io
import json
import math
import os
import re
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_NAME = "llm-perplexity-frontier"
VOLUME_NAME = "perplexity-eval-vol"
HF_SECRET_NAME = os.environ.get("MODAL_HF_SECRET", "huggingface")

SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
HF_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
REV_RE = re.compile(r"^[A-Za-z0-9._/-]{1,64}$")


def validate_model_meta(meta: dict) -> None:
    key = str(meta.get("key", ""))
    if not SLUG_RE.match(key):
        raise ValueError(f"Invalid model key: {key!r}")
    for field in ("base_hf_id", "it_hf_id"):
        val = meta.get(field)
        if val and not HF_ID_RE.match(str(val)):
            raise ValueError(f"Invalid Hugging Face repo ID in {field}: {val!r}")
    if rev := meta.get("revision"):
        if not REV_RE.match(str(rev)) or ".." in str(rev):
            raise ValueError(f"Invalid revision: {rev!r}")

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "accelerate>=1.2.0",
        "hf-xet>=1.1.0",
        "huggingface-hub>=0.28.0",
        "protobuf>=4.25.0",
        "rich>=13.9.0",
        "safetensors>=0.5.0",
        "sentencepiece>=0.2.0",
        "torch>=2.6.0",
        "tqdm>=4.67.0",
        "transformers>=5.20.0",
    )
    .env(
        {
            "HF_HOME": "/tmp/hf_cache",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
)


def compute_byte_perplexity(
    hf_id: str,
    docs: list[dict],
    max_length: int = 4096,
    stride: int = 2048,
    revision: str | None = None,
) -> dict:
    """Score documents with a fixed-context sliding window and normalize by UTF-8 bytes."""
    import torch
    from tqdm import tqdm
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    if not HF_ID_RE.match(hf_id):
        raise ValueError(f"Refusing invalid Hugging Face repo ID: {hf_id!r}")

    # Enforce safetensors (no pickle deserialization) and disallow remote custom code execution.
    tokenizer = AutoTokenizer.from_pretrained(
        hf_id, revision=revision, trust_remote_code=False
    )
    load_kwargs = {
        "dtype": torch.bfloat16,
        "device_map": "auto",
        "trust_remote_code": False,
        "use_safetensors": True,
        "revision": revision,
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(hf_id, **load_kwargs)
    except ValueError:
        model = AutoModelForImageTextToText.from_pretrained(hf_id, **load_kwargs)
    model.eval()
    device = next(model.parameters()).device

    total_nll = 0.0
    total_bytes = 0
    total_tokens = 0
    domain_nll: dict[str, float] = defaultdict(float)
    domain_bytes: dict[str, int] = defaultdict(int)

    t0 = time.perf_counter()
    for doc in tqdm(docs, desc=hf_id.split("/")[-1], leave=False):
        text = doc["text"]
        if not text:
            continue
        doc_bytes = len(text.encode("utf-8"))
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        if not token_ids:
            continue

        if tokenizer.bos_token_id is not None:
            token_ids = [tokenizer.bos_token_id, *token_ids]
        elif len(token_ids) < 2:
            continue

        inputs = torch.tensor([token_ids], dtype=torch.long)
        seq_len = inputs.size(1)
        prev_end = 0
        doc_nll = 0.0
        doc_tokens = 0

        for begin in range(0, seq_len, stride):
            end = min(begin + max_length, seq_len)
            trg_len = end - prev_end
            if trg_len <= 0:
                break

            chunk = inputs[:, begin:end].clone()
            if tokenizer.bos_token_id is not None and begin > 0:
                # Preserve <bos> at index 0 as the attention sink on subsequent windows
                chunk[0, 0] = tokenizer.bos_token_id

            chunk = chunk.to(device)
            targets = chunk.clone()
            targets[:, :-trg_len] = -100
            if begin > 0:
                targets[:, 0] = -100

            with torch.inference_mode():
                out = model(input_ids=chunk, labels=targets)
                valid_tokens = int((targets[:, 1:] != -100).sum().item())
                if valid_tokens > 0:
                    doc_nll += float(out.loss.item()) * valid_tokens
                    doc_tokens += valid_tokens

            prev_end = end
            if end == seq_len:
                break

        domain = doc.get("domain", "unknown")
        total_nll += doc_nll
        total_bytes += doc_bytes
        total_tokens += doc_tokens
        domain_nll[domain] += doc_nll
        domain_bytes[domain] += doc_bytes

    elapsed = time.perf_counter() - t0
    nats_per_byte = total_nll / max(total_bytes, 1)
    bits_per_byte = nats_per_byte / math.log(2)
    token_loss = total_nll / max(total_tokens, 1)

    return {
        "evaluated_hf_id": hf_id,
        "max_length": max_length,
        "stride": stride,
        "dtype": "bfloat16",
        "total_utf8_bytes": total_bytes,
        "total_scored_tokens": total_tokens,
        "bytes_per_token": round(total_bytes / max(total_tokens, 1), 4),
        "nats_per_byte": round(nats_per_byte, 6),
        "bits_per_byte": round(bits_per_byte, 6),
        "token_loss_nats": round(token_loss, 6),
        "token_ppl": round(math.exp(min(token_loss, 20.0)), 4),
        "domain_bpb": {
            d: round(domain_nll[d] / (domain_bytes[d] * math.log(2)), 6)
            for d in sorted(domain_bytes)
            if domain_bytes[d] > 0
        },
        "domain_nats_per_byte": {
            d: round(domain_nll[d] / domain_bytes[d], 6)
            for d in sorted(domain_bytes)
            if domain_bytes[d] > 0
        },
        "elapsed_sec": round(elapsed, 2),
    }


def _evaluate_worker(
    model_meta: dict,
    variant: str,
    max_length: int,
    stride: int,
    max_docs: int | None,
) -> dict:
    # Normalize legacy Hugging Face token env var names if present
    if not os.environ.get("HF_TOKEN"):
        for alt in ("HUGGINGFACE_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            if os.environ.get(alt):
                os.environ["HF_TOKEN"] = os.environ[alt]
                break

    vol.reload()
    corpus_path = Path("/vol/data/corpus.jsonl")
    docs = [
        json.loads(line)
        for line in corpus_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if max_docs:
        docs = docs[:max_docs]

    validate_model_meta(model_meta)
    if variant not in ("base", "it"):
        raise ValueError(f"Invalid variant: {variant!r}")
    hf_id = model_meta["base_hf_id"] if variant == "base" else model_meta["it_hf_id"]
    print(f"[{model_meta['key']} ({variant})] Evaluating {hf_id} on {len(docs)} docs...")

    metrics = compute_byte_perplexity(
        hf_id,
        docs,
        max_length=max_length,
        stride=stride,
        revision=model_meta.get("revision"),
    )
    record = {
        "key": model_meta["key"],
        "lab": model_meta.get("lab", "Google DeepMind"),
        "variant": variant,
        "family": model_meta["family"],
        "generation": model_meta["generation"],
        "size_label": model_meta["size_label"],
        "total_params_b": model_meta["total_params_b"],
        "active_params_b": model_meta["active_params_b"],
        "is_moe": model_meta.get("is_moe", False),
        "release_date": model_meta["release_date"],
        **metrics,
    }

    out_file = Path(f"/vol/results/by_model/{model_meta['key']}__{variant}.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(record), encoding="utf-8")
    vol.commit()

    print(
        f"[{model_meta['key']} ({variant})] Done in {metrics['elapsed_sec']:.1f}s | "
        f"BPB={metrics['bits_per_byte']:.4f}"
    )
    return record


@app.function(
    image=image,
    gpu="L40S",
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name(HF_SECRET_NAME)],
    timeout=3600,
    max_containers=8,
)
def eval_small_medium(
    model_meta: dict,
    variant: str,
    max_length: int,
    stride: int,
    max_docs: int | None,
) -> dict:
    return _evaluate_worker(model_meta, variant, max_length, stride, max_docs)


@app.function(
    image=image,
    gpu="A100-80GB",
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name(HF_SECRET_NAME)],
    ephemeral_disk=524288,
    timeout=3600,
    max_containers=4,
)
def eval_large(
    model_meta: dict,
    variant: str,
    max_length: int,
    stride: int,
    max_docs: int | None,
) -> dict:
    return _evaluate_worker(model_meta, variant, max_length, stride, max_docs)


@app.function(image=image, volumes={"/vol": vol}, timeout=7200)
def orchestrate(
    selected_models: list[dict],
    variants: list[str],
    max_length: int,
    stride: int,
    max_docs: int | None,
    overwrite: bool,
) -> list[dict]:
    """Cloud coordinator: spawns GPU workers in parallel and merges per-model results."""
    vol.reload()
    by_model_dir = Path("/vol/results/by_model")
    by_model_dir.mkdir(parents=True, exist_ok=True)

    handles = []
    for m in selected_models:
        for variant in variants:
            marker = by_model_dir / f"{m['key']}__{variant}.json"
            if marker.exists() and not overwrite:
                print(f"Skipping {m['key']} ({variant}) — cached in Volume.")
                continue

            is_large = m.get("size_bucket") == "large" or m.get("total_params_b", 0) > 14.0
            worker_fn = eval_large if is_large else eval_small_medium
            gpu_tag = "A100-80GB" if is_large else "L40S"
            print(f"Spawning {m['key']} ({variant}) on {gpu_tag}...")
            handles.append((m["key"], variant, worker_fn.spawn(m, variant, max_length, stride, max_docs)))

    for key, variant, handle in handles:
        try:
            handle.get()
        except Exception as exc:
            print(f"ERROR evaluating {key} ({variant}): {exc}")

    vol.reload()
    rows = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(by_model_dir.glob("*.json"))
    ]
    rows.sort(key=lambda r: (r["generation"], r["active_params_b"], r["variant"]))

    merged = Path("/vol/results/perplexity_results.jsonl")
    merged.parent.mkdir(parents=True, exist_ok=True)
    merged.write_text(
        "\n".join(json.dumps(r) for r in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )
    vol.commit()
    return rows


def _select_models(cfg: dict, buckets: str, models_csv: str) -> list[dict]:
    registry = {m["key"]: m for m in cfg["models"]}
    if models_csv:
        return [registry[k.strip()] for k in models_csv.split(",") if k.strip() in registry]
    wanted = {b.strip() for b in buckets.split(",") if b.strip()}
    return cfg["models"] if "all" in wanted else [m for m in cfg["models"] if m["size_bucket"] in wanted]


def _sync_to_local(local_output: Path) -> list[dict]:
    raw = b"".join(vol.read_file("results/perplexity_results.jsonl")).decode("utf-8")
    local_output.parent.mkdir(parents=True, exist_ok=True)
    local_output.write_text(raw, encoding="utf-8")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def _print_table(rows: list[dict], out_path: Path) -> None:
    from rich.console import Console
    from rich.table import Table

    table = Table(title=f"Perplexity Results -> {out_path}")
    table.add_column("Key", style="cyan")
    table.add_column("Variant")
    table.add_column("Bits/Byte", justify="right")
    table.add_column("Nats/Byte", justify="right")
    table.add_column("Token PPL", justify="right")
    table.add_column("GPU Time", justify="right")

    for r in rows:
        table.add_row(
            r["key"],
            r["variant"],
            f"{r['bits_per_byte']:.4f}",
            f"{r['nats_per_byte']:.4f}",
            f"{r['token_ppl']:.2f}",
            f"{r.get('elapsed_sec', 0.0):.1f}s",
        )
    Console().print(table)


@app.local_entrypoint()
def main(
    buckets: str = "all",
    models: str = "",
    also_eval_it: bool = False,
    max_length: int = 4096,
    stride: int = 2048,
    max_docs: int = 0,
    overwrite: bool = False,
    sync_only: bool = False,
    corpus: str = "data/corpus.jsonl",
    config: str = "configs/models.json",
    output: str = "results/perplexity_results.jsonl",
) -> None:
    local_output = PROJECT_ROOT / output
    if sync_only:
        _print_table(_sync_to_local(local_output), local_output)
        return

    local_corpus = PROJECT_ROOT / corpus
    if not local_corpus.exists():
        raise SystemExit(f"Corpus missing at {local_corpus}. Run `uv run python scripts/dataset.py` first.")

    cfg = json.loads((PROJECT_ROOT / config).read_text(encoding="utf-8"))
    selected = _select_models(cfg, buckets=buckets, models_csv=models)
    for m in selected:
        validate_model_meta(m)
    variants = ["base", "it"] if also_eval_it else ["base"]

    # Upload corpus and preserve any existing local checkpoints in the Modal Volume
    with vol.batch_upload(force=True) as batch:
        batch.put_file(local_corpus, "data/corpus.jsonl")
        if local_output.exists() and not overwrite:
            for line in local_output.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    rec_key = str(rec.get("key", ""))
                    rec_var = str(rec.get("variant", "base"))
                    if not SLUG_RE.match(rec_key) or rec_var not in ("base", "it"):
                        raise ValueError(f"Invalid checkpoint key/variant in {local_output}: {rec_key!r}/{rec_var!r}")
                    remote_key = f"results/by_model/{rec_key}__{rec_var}.json"
                    batch.put_file(io.BytesIO(json.dumps(rec).encode("utf-8")), remote_key)

    print(f"Dispatching {len(selected)} model(s) on Modal (window={max_length}/{stride})...")
    rows = orchestrate.remote(
        selected_models=selected,
        variants=variants,
        max_length=max_length,
        stride=stride,
        max_docs=max_docs if max_docs > 0 else None,
        overwrite=overwrite,
    )
    _sync_to_local(local_output)
    _print_table(rows, local_output)
