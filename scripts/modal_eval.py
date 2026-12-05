#!/usr/bin/env python3
"""Parallel serverless GPU perplexity evaluation on Modal.

Runs Gemma 1-4 (or custom HF models) concurrently across cloud GPUs:
  - `small` / `medium` (<=12B): NVIDIA L40S (48 GB VRAM)
  - `large` (26B-31B): NVIDIA A100-80GB (80 GB VRAM)

Supports both interactive runs (auto-syncs `results/perplexity_results.jsonl` locally)
and fully detached cloud runs (`modal run --detach scripts/modal_eval.py ...`) where
you can close your laptop and sync results later with `--sync-only`.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent

APP_NAME = "llm-perplexity-frontier"
VOLUME_NAME = "perplexity-eval-vol"
HF_SECRET_NAME = os.environ.get("MODAL_HF_SECRET", "huggingface")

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
            "HF_HOME": "/vol/hf_cache",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_file(SCRIPTS_DIR / "eval_perplexity.py", "/root/eval_perplexity.py")
)


def _ensure_hf_token_env() -> None:
    """Normalize legacy secret key names (e.g. HUGGINGFACE_TOKEN) to HF_TOKEN."""
    if not os.environ.get("HF_TOKEN"):
        for alt in ("HUGGINGFACE_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            if os.environ.get(alt):
                os.environ["HF_TOKEN"] = os.environ[alt]
                break


def _run_worker(
    model_meta: dict,
    variant: str,
    max_length: int,
    stride: int,
    max_docs: int | None,
) -> dict:
    """Execute sliding-window byte-normalized perplexity on a single GPU container."""
    import torch

    _ensure_hf_token_env()
    sys.path.insert(0, "/root")
    from eval_perplexity import evaluate_model_on_corpus

    vol.reload()
    corpus_path = Path("/vol/data/corpus.jsonl")
    if not corpus_path.exists():
        raise FileNotFoundError("Missing /vol/data/corpus.jsonl inside Modal Volume.")

    docs = [
        json.loads(line)
        for line in corpus_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if max_docs is not None and max_docs > 0:
        docs = docs[:max_docs]

    hf_id = model_meta["base_hf_id"] if variant == "base" else model_meta["it_hf_id"]
    print(f"[{model_meta['key']} ({variant})] Evaluating {hf_id} on {len(docs)} docs...")

    metrics = evaluate_model_on_corpus(
        hf_id=hf_id,
        docs=docs,
        device="cuda",
        dtype=torch.bfloat16,
        max_length=max_length,
        stride=stride,
    )

    record = {
        "key": model_meta["key"],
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
        f"BPB={metrics['bits_per_byte']:.4f} | nats/byte={metrics['nats_per_byte']:.4f}"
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
def eval_on_l40s(
    model_meta: dict,
    variant: str,
    max_length: int,
    stride: int,
    max_docs: int | None,
) -> dict:
    return _run_worker(model_meta, variant, max_length, stride, max_docs)


@app.function(
    image=image,
    gpu="A100-80GB",
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name(HF_SECRET_NAME)],
    timeout=3600,
    max_containers=4,
)
def eval_on_a100_80gb(
    model_meta: dict,
    variant: str,
    max_length: int,
    stride: int,
    max_docs: int | None,
) -> dict:
    return _run_worker(model_meta, variant, max_length, stride, max_docs)


def _consolidate_volume_results() -> list[dict]:
    """Merge all atomic per-model JSON files on /vol into /vol/results/perplexity_results.jsonl."""
    vol.reload()
    by_model_dir = Path("/vol/results/by_model")
    rows: list[dict] = []
    if by_model_dir.exists():
        for p in sorted(by_model_dir.glob("*.json")):
            try:
                rows.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception:
                continue

    rows.sort(key=lambda x: (x["generation"], x["active_params_b"], x["variant"]))
    merged_path = Path("/vol/results/perplexity_results.jsonl")
    merged_path.parent.mkdir(parents=True, exist_ok=True)
    merged_path.write_text(
        "\n".join(json.dumps(r) for r in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )
    vol.commit()
    return rows


@app.function(
    image=image,
    volumes={"/vol": vol},
    timeout=7200,
)
def orchestrate_eval(
    selected_models: list[dict],
    variants: list[str],
    max_length: int,
    stride: int,
    max_docs: int | None,
    overwrite: bool,
) -> list[dict]:
    """Cloud-side coordinator so `modal run --detach` continues even if laptop disconnects."""
    vol.reload()
    by_model_dir = Path("/vol/results/by_model")
    by_model_dir.mkdir(parents=True, exist_ok=True)

    handles = []
    for m in selected_models:
        for variant in variants:
            marker = by_model_dir / f"{m['key']}__{variant}.json"
            if marker.exists() and not overwrite:
                print(f"Skipping {m['key']} ({variant}) — already cached in Modal Volume.")
                continue

            # Route >14B total parameter models (26B MoE, 27B, 31B) to A100-80GB, else L40S
            is_large = m.get("size_bucket") == "large" or m.get("total_params_b", 0) > 14.0
            fn = eval_on_a100_80gb if is_large else eval_on_l40s
            gpu_label = "A100-80GB" if is_large else "L40S"
            print(f"Spawning {m['key']} ({variant}) on {gpu_label}...")
            call = fn.spawn(m, variant, max_length, stride, max_docs)
            handles.append((m["key"], variant, call))

    for key, variant, call in handles:
        try:
            call.get()
        except Exception as exc:
            print(f"ERROR evaluating {key} ({variant}): {exc}")

    return _consolidate_volume_results()


def _select_models(cfg: dict, buckets: str, models_arg: str) -> list[dict]:
    registry = {m["key"]: m for m in cfg["models"]}
    if models_arg:
        chosen = []
        for item in [x.strip() for x in models_arg.split(",") if x.strip()]:
            if item in registry:
                chosen.append(registry[item])
            else:
                slug = item.split("/")[-1].lower()
                chosen.append(
                    {
                        "key": slug,
                        "family": "Custom",
                        "generation": 0,
                        "size_label": slug,
                        "size_bucket": "medium",
                        "total_params_b": 7.0,
                        "active_params_b": 7.0,
                        "is_moe": False,
                        "release_date": "2024-01-01",
                        "base_hf_id": item,
                        "it_hf_id": item,
                    }
                )
        return chosen

    wanted = {b.strip() for b in buckets.split(",") if b.strip()}
    if "all" in wanted:
        return cfg["models"]
    return [m for m in cfg["models"] if m["size_bucket"] in wanted]


def _sync_volume_results_to_local(local_output: Path) -> list[dict]:
    remote_rel = "results/perplexity_results.jsonl"
    try:
        raw = b"".join(vol.read_file(remote_rel)).decode("utf-8")
    except Exception as exc:
        raise SystemExit(f"Could not read {remote_rel} from Volume '{VOLUME_NAME}': {exc}")

    local_output.parent.mkdir(parents=True, exist_ok=True)
    local_output.write_text(raw, encoding="utf-8")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def _print_summary(rows: list[dict], out_path: Path) -> None:
    from rich.console import Console
    from rich.table import Table

    console = Console()
    if not rows:
        console.print("[yellow]No completed evaluation rows found.[/yellow]")
        return

    table = Table(title=f"Modal Perplexity Results -> {out_path}")
    table.add_column("Key", style="cyan")
    table.add_column("Variant")
    table.add_column("Bits/Byte", justify="right")
    table.add_column("Nats/Byte", justify="right")
    table.add_column("Token PPL", justify="right")
    table.add_column("GPU Secs", justify="right")

    for r in rows:
        table.add_row(
            r["key"],
            r["variant"],
            f"{r['bits_per_byte']:.4f}",
            f"{r['nats_per_byte']:.4f}",
            f"{r['token_ppl']:.2f}",
            f"{r.get('elapsed_sec', 0.0):.1f}s",
        )
    console.print(table)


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
    config: str = "configs/gemma_models.json",
    output: str = "results/perplexity_results.jsonl",
) -> None:
    local_output = PROJECT_ROOT / output

    if sync_only:
        rows = _sync_volume_results_to_local(local_output)
        _print_summary(rows, local_output)
        return

    local_corpus = PROJECT_ROOT / corpus
    local_config = PROJECT_ROOT / config
    if not local_corpus.exists():
        raise SystemExit(
            f"Corpus not found at {local_corpus}. Run `uv run python scripts/build_corpus.py` first."
        )

    cfg = json.loads(local_config.read_text(encoding="utf-8"))
    selected = _select_models(cfg, buckets=buckets, models_arg=models)
    variants = ["base", "it"] if also_eval_it else ["base"]

    # Upload corpus + seed Volume with any already-completed local checkpoints
    with vol.batch_upload(force=True) as batch:
        batch.put_file(local_corpus, "data/corpus.jsonl")
        if local_output.exists() and not overwrite:
            for line in local_output.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    tmp_bytes = json.dumps(rec).encode("utf-8")
                    remote_marker = (
                        f"results/by_model/{rec['key']}__{rec.get('variant', 'base')}.json"
                    )
                    import io

                    batch.put_file(io.BytesIO(tmp_bytes), remote_marker)

    print(
        f"Launching Modal cloud orchestrator for {len(selected)} model(s) "
        f"(variants={variants}, window={max_length}/{stride})..."
    )
    rows = orchestrate_eval.remote(
        selected_models=selected,
        variants=variants,
        max_length=max_length,
        stride=stride,
        max_docs=max_docs if max_docs > 0 else None,
        overwrite=overwrite,
    )

    # If still attached locally when finished, sync results down automatically
    _sync_volume_results_to_local(local_output)
    _print_summary(rows, local_output)
