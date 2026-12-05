#!/usr/bin/env python3
"""Compile evaluation results, ECI scores, and corpus metadata into `site/data.js`."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from rich.console import Console

console = Console()


def build_payload(
    config_path: Path,
    results_path: Path,
    eci_path: Path,
    corpus_path: Path,
) -> dict:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    reg_by_key = {m["key"]: m for m in cfg["models"]}

    eci_map = (
        json.loads(eci_path.read_text(encoding="utf-8")) if eci_path.exists() else {}
    )

    results = []
    if results_path.exists():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("variant", "base") != "base":
                continue
            key = row["key"]
            meta = reg_by_key.get(key, {})
            eci_info = eci_map.get(key, {})

            results.append(
                {
                    "key": key,
                    "lab": row.get("lab") or meta.get("lab", "Google DeepMind"),
                    "family": row["family"],
                    "generation": row["generation"],
                    "size_label": row["size_label"],
                    "total_params_b": row["total_params_b"],
                    "active_params_b": row["active_params_b"],
                    "is_moe": bool(row.get("is_moe", False)),
                    "release_date": row["release_date"],
                    "base_hf_id": meta.get("base_hf_id", row.get("evaluated_hf_id", "")),
                    "it_hf_id": meta.get("it_hf_id", ""),
                    "bits_per_byte": row["bits_per_byte"],
                    "nats_per_byte": row["nats_per_byte"],
                    "token_ppl": row["token_ppl"],
                    "bytes_per_token": row["bytes_per_token"],
                    "domain_bpb": row.get("domain_bpb", {}),
                    "domain_nats_per_byte": row.get("domain_nats_per_byte", {}),
                    "eci": eci_info.get("eci"),
                    "eci_ci_low": eci_info.get("eci_ci_low"),
                    "eci_ci_high": eci_info.get("eci_ci_high"),
                    "eci_source": eci_info.get("source", ""),
                }
            )

    results.sort(key=lambda r: (r["release_date"], r["active_params_b"]))

    corpus_stats = {"docs": 0, "total_bytes": 0, "domains": {}, "min_date": None}
    if corpus_path.exists():
        dates = []
        for line in corpus_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            doc = json.loads(line)
            dom = doc.get("domain", "unknown")
            b = int(doc.get("utf8_bytes", 0))
            corpus_stats["docs"] += 1
            corpus_stats["total_bytes"] += b
            corpus_stats["domains"][dom] = corpus_stats["domains"].get(dom, 0) + b
            if doc.get("created_at"):
                dates.append(doc["created_at"])
        if dates:
            corpus_stats["min_date"] = min(dates)

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "cutoff_date": cfg.get("cutoff_date", "2026-06-01"),
        "window": {"max_length": 4096, "stride": 2048},
        "corpus": corpus_stats,
        "models": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/models.json"))
    parser.add_argument("--results", type=Path, default=Path("results/perplexity_results.jsonl"))
    parser.add_argument("--eci", type=Path, default=Path("data/eci_scores.json"))
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("site"))
    args = parser.parse_args()

    payload = build_payload(args.config, args.results, args.eci, args.corpus)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    json_path = args.out_dir / "data.json"
    js_path = args.out_dir / "data.js"
    json_str = json.dumps(payload, indent=2)
    json_path.write_text(json_str + "\n", encoding="utf-8")
    # Escape closing script sequences and JS line terminators for safe inline/script loading
    safe_js = (
        json_str.replace("</", "<\\/")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    js_path.write_text(f"window.SUBSTRATE_DATA = {safe_js};\n", encoding="utf-8")

    console.print(
        f"[bold green]Exported {len(payload['models'])} models[/bold green] -> {js_path} & {json_path}"
    )


if __name__ == "__main__":
    main()
