#!/usr/bin/env python3
"""Evaluate byte-normalized pretraining loss (BPB & nats/byte) across LLMs.

Features:
  - Fixed-context strided sliding window (`--max-length 4096 --stride 2048`) for fair
    cross-generation comparison regardless of native context length (8K vs. 256K).
  - Tokenizer-agnostic byte normalization (`bits_per_byte` and `nats_per_byte`), plus
    per-domain breakdowns (`arxiv`, `code`, `wikipedia`, `paloma`).
  - Handles both text-only (`AutoModelForCausalLM`) and multimodal (`Gemma 3/4`) HF checkpoints.
  - Incremental checkpointing to `results/perplexity_results.jsonl` with automatic resume.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import torch
from rich.console import Console
from rich.table import Table
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
)

console = Console()


def detect_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def free_accelerator_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def load_causal_model(hf_id: str, device: str, dtype: torch.dtype):
    """Load CausalLM backbone, falling back to ImageTextToText for multimodal configs."""
    load_kwargs: dict = {"dtype": dtype, "trust_remote_code": False}
    if device == "cuda":
        load_kwargs["device_map"] = "auto"

    try:
        model = AutoModelForCausalLM.from_pretrained(hf_id, **load_kwargs)
    except ValueError:
        model = AutoModelForImageTextToText.from_pretrained(hf_id, **load_kwargs)

    if device != "cuda":
        model = model.to(device)
    model.eval()
    return model


def evaluate_model_on_corpus(
    hf_id: str,
    docs: list[dict],
    device: str,
    dtype: torch.dtype,
    max_length: int,
    stride: int,
) -> dict:
    """Compute overall and per-domain NLL, nats/byte, and bits/byte via sliding window."""
    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    model = load_causal_model(hf_id, device=device, dtype=dtype)
    model_device = next(model.parameters()).device

    total_nll_nats = 0.0
    total_bytes = 0
    total_scored_tokens = 0

    domain_nll: dict[str, float] = defaultdict(float)
    domain_bytes: dict[str, int] = defaultdict(int)

    t0 = time.perf_counter()
    for doc in tqdm(docs, desc=hf_id.split("/")[-1], leave=False):
        text = doc["text"]
        if not text:
            continue
        dom = doc.get("domain", "unknown")
        doc_bytes = len(text.encode("utf-8"))

        token_ids = tokenizer.encode(text, add_special_tokens=False)
        if not token_ids:
            continue
        if tokenizer.bos_token_id is not None:
            token_ids = [tokenizer.bos_token_id] + token_ids
        elif len(token_ids) < 2:
            # Without BOS, CausalLM needs at least 2 tokens to predict token_ids[1:]
            continue

        input_tensor = torch.tensor([token_ids], dtype=torch.long)
        seq_len = input_tensor.size(1)
        prev_end = 0
        doc_nll = 0.0
        doc_tokens = 0

        for begin in range(0, seq_len, stride):
            end = min(begin + max_length, seq_len)
            trg_len = end - prev_end

            chunk = input_tensor[:, begin:end].to(model_device)
            targets = chunk.clone()
            targets[:, :-trg_len] = -100

            with torch.inference_mode():
                outputs = model(input_ids=chunk, labels=targets)
                valid_tokens = int((targets[:, 1:] != -100).sum().item())
                if valid_tokens > 0:
                    doc_nll += float(outputs.loss.item()) * valid_tokens
                    doc_tokens += valid_tokens

            prev_end = end
            if end == seq_len:
                break

        total_nll_nats += doc_nll
        total_bytes += doc_bytes
        total_scored_tokens += doc_tokens
        domain_nll[dom] += doc_nll
        domain_bytes[dom] += doc_bytes

    elapsed = time.perf_counter() - t0
    del model
    free_accelerator_memory()

    nats_per_byte = total_nll_nats / max(total_bytes, 1)
    bpb = nats_per_byte / math.log(2)
    token_nll = total_nll_nats / max(total_scored_tokens, 1)

    per_domain_bpb = {
        dom: (domain_nll[dom] / (domain_bytes[dom] * math.log(2)))
        for dom in sorted(domain_bytes)
        if domain_bytes[dom] > 0
    }
    per_domain_nats_per_byte = {
        dom: (domain_nll[dom] / domain_bytes[dom])
        for dom in sorted(domain_bytes)
        if domain_bytes[dom] > 0
    }

    return {
        "evaluated_hf_id": hf_id,
        "max_length": max_length,
        "stride": stride,
        "dtype": str(dtype).replace("torch.", ""),
        "total_utf8_bytes": total_bytes,
        "total_scored_tokens": total_scored_tokens,
        "bytes_per_token": total_bytes / max(total_scored_tokens, 1),
        "nats_per_byte": round(nats_per_byte, 6),
        "bits_per_byte": round(bpb, 6),
        "token_loss_nats": round(token_nll, 6),
        "token_ppl": round(math.exp(min(token_nll, 20.0)), 4),
        "domain_bpb": {k: round(v, 6) for k, v in per_domain_bpb.items()},
        "domain_nats_per_byte": {
            k: round(v, 6) for k, v in per_domain_nats_per_byte.items()
        },
        "elapsed_sec": round(elapsed, 2),
    }


def load_existing_results(path: Path) -> dict[tuple[str, str], dict]:
    if not path.exists():
        return {}
    results: dict[tuple[str, str], dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            results[(rec["key"], rec.get("variant", "base"))] = rec
    return results


def append_result(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/gemma_models.json"),
        help="Path to model registry JSON.",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("data/corpus.jsonl"),
        help="Path to evaluation corpus JSONL.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/perplexity_results.jsonl"),
        help="Output JSONL for incremental evaluation results.",
    )
    parser.add_argument(
        "--buckets",
        default="small,medium",
        help="Comma-separated size buckets to run: small (<=4.5B), medium (<=12B), large (26B-31B), or all.",
    )
    parser.add_argument(
        "--models",
        default=None,
        help="Optional comma-separated model keys or custom Hugging Face IDs to evaluate.",
    )
    parser.add_argument(
        "--also-eval-it",
        action="store_true",
        help="Also evaluate perplexity on the instruction-tuned (-it) checkpoint to measure post-training loss shift.",
    )
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--stride", type=int, default=2048)
    parser.add_argument(
        "--max-docs",
        type=int,
        default=None,
        help="Optional cap on number of documents (useful for quick smoke tests).",
    )
    parser.add_argument("--device", default=None, help="cuda, mps, or cpu (auto-detected if omitted).")
    parser.add_argument("--overwrite", action="store_true", help="Re-run even if already present in output.")
    args = parser.parse_args()

    if not args.corpus.exists():
        raise SystemExit(
            f"Corpus not found at {args.corpus}. Run `uv run python scripts/build_corpus.py` first."
        )

    docs = [
        json.loads(line)
        for line in args.corpus.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.max_docs is not None:
        docs = docs[: args.max_docs]

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    registry = {m["key"]: m for m in cfg["models"]}

    selected_models: list[dict] = []
    if args.models:
        for item in [x.strip() for x in args.models.split(",") if x.strip()]:
            if item in registry:
                selected_models.append(registry[item])
            else:
                # Allow ad-hoc HF model IDs (e.g. gpt2 for smoke tests)
                slug = item.split("/")[-1].lower()
                selected_models.append(
                    {
                        "key": slug,
                        "family": "Custom",
                        "generation": 0,
                        "size_label": slug,
                        "size_bucket": "custom",
                        "total_params_b": 0.0,
                        "active_params_b": 0.0,
                        "is_moe": False,
                        "release_date": "2024-01-01",
                        "base_hf_id": item,
                        "it_hf_id": item,
                    }
                )
    else:
        wanted = {b.strip() for b in args.buckets.split(",") if b.strip()}
        if "all" in wanted:
            selected_models = cfg["models"]
        else:
            selected_models = [
                m for m in cfg["models"] if m["size_bucket"] in wanted
            ]

    device = args.device or detect_device()
    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32
    console.print(
        f"[bold]Evaluating {len(selected_models)} model(s) on {len(docs)} docs "
        f"(device={device}, dtype={dtype}, window={args.max_length}/{args.stride})[/bold]"
    )

    if args.overwrite and args.output.exists():
        args.output.unlink()
    existing = load_existing_results(args.output)

    variants = ["base", "it"] if args.also_eval_it else ["base"]
    for m in selected_models:
        for variant in variants:
            if (m["key"], variant) in existing and not args.overwrite:
                console.print(f"[dim]Skipping {m['key']} ({variant}) — already in {args.output}[/dim]")
                continue

            hf_id = m["base_hf_id"] if variant == "base" else m["it_hf_id"]
            console.print(f"[cyan]-> Running {m['key']} ({variant}): {hf_id}[/cyan]")
            try:
                metrics = evaluate_model_on_corpus(
                    hf_id=hf_id,
                    docs=docs,
                    device=device,
                    dtype=dtype,
                    max_length=args.max_length,
                    stride=args.stride,
                )
            except Exception as exc:
                console.print(f"[red]Failed on {hf_id}: {exc}[/red]")
                free_accelerator_memory()
                continue

            record = {
                "key": m["key"],
                "variant": variant,
                "family": m["family"],
                "generation": m["generation"],
                "size_label": m["size_label"],
                "total_params_b": m["total_params_b"],
                "active_params_b": m["active_params_b"],
                "is_moe": m.get("is_moe", False),
                "release_date": m["release_date"],
                **metrics,
            }
            append_result(args.output, record)
            existing[(m["key"], variant)] = record
            console.print(
                f"   [green]Done[/green] in {metrics['elapsed_sec']:.1f}s | "
                f"BPB: [bold]{metrics['bits_per_byte']:.4f}[/bold] | "
                f"nats/byte: {metrics['nats_per_byte']:.4f} | "
                f"token PPL: {metrics['token_ppl']:.2f}"
            )

    # Display summary table
    all_rows = list(load_existing_results(args.output).values())
    if all_rows:
        table = Table(title=f"Perplexity Results ({args.output})")
        table.add_column("Key", style="cyan")
        table.add_column("Variant")
        table.add_column("Bits/Byte", justify="right")
        table.add_column("Nats/Byte", justify="right")
        table.add_column("Bytes/Tok", justify="right")
        table.add_column("Token PPL", justify="right")
        for r in sorted(all_rows, key=lambda x: (x["generation"], x["active_params_b"], x["variant"])):
            table.add_row(
                r["key"],
                r["variant"],
                f"{r['bits_per_byte']:.4f}",
                f"{r['nats_per_byte']:.4f}",
                f"{r['bytes_per_token']:.2f}",
                f"{r['token_ppl']:.2f}",
            )
        console.print(table)


if __name__ == "__main__":
    main()
