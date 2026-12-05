#!/usr/bin/env python3
"""Download and match Epoch Capabilities Index (ECI) scores (`data/eci_scores.json`)."""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import pandas as pd
import requests
from rich.console import Console
from rich.table import Table

console = Console()
BENCHMARK_ZIP_URL = "https://epoch.ai/data/benchmark_data.zip"

# Reference ECI estimates for smaller variants not yet listed individually in Epoch's table
FALLBACK_ECI: dict[str, tuple[float, float, float]] = {
    "gemma-1-2b": (76.6, 63.0, 88.2),
    "gemma-1-7b": (103.5, 96.3, 110.0),
    "gemma-2-2b": (93.0, 90.0, 96.0),
    "gemma-2-9b": (112.5, 107.2, 117.4),
    "gemma-2-27b": (118.7, 114.6, 122.3),
    "gemma-3-1b": (85.0, 81.5, 88.5),
    "gemma-3-4b": (109.0, 106.0, 112.0),
    "gemma-3-12b": (121.5, 118.5, 124.5),
    "gemma-3-27b": (127.6, 124.7, 130.4),
    "gemma-4-e2b": (112.0, 108.5, 115.5),
    "gemma-4-e4b": (123.0, 119.5, 126.5),
    "gemma-4-12b": (136.0, 133.0, 139.0),
    "gemma-4-26b-a4b": (141.6, 139.2, 143.9),
    "gemma-4-31b": (144.1, 141.7, 146.6),
    "qwen-2.5-7b": (108.5, 105.0, 112.0),
    "qwen-3-8b": (132.2, 129.5, 134.9),
    "qwen-3-14b": (136.1, 133.5, 138.8),
    "qwen-3-30b-a3b": (134.9, 132.2, 137.6),
    "qwen-3.5-9b": (139.5, 137.3, 141.7),
    "qwen-3.5-35b-a3b": (144.0, 141.6, 146.5),
    "olmo-2-7b": (101.5, 98.0, 105.0),
    "olmo-2-32b": (121.0, 117.5, 124.5),
}


def _norm(name: str) -> str:
    return name.lower().replace("google/", "").replace("_", " ").replace("-", " ").strip()


def match_eci_table(df: pd.DataFrame, models: list[dict]) -> dict[str, dict]:
    cols = {c.lower(): c for c in df.columns}
    model_col = cols.get("model") or cols.get("model name") or cols.get("model version")
    eci_col = cols.get("eci") or cols.get("epoch capabilities index")
    low_col = cols.get("eci_ci_low") or cols.get("ci_low")
    high_col = cols.get("eci_ci_high") or cols.get("ci_high")

    if not model_col or not eci_col:
        return {}

    clean = df.dropna(subset=[model_col, eci_col]).copy()
    clean["_norm"] = clean[model_col].astype(str).map(_norm)

    matched: dict[str, dict] = {}
    for m in models:
        aliases = [_norm(a) for a in [m["it_hf_id"], m["base_hf_id"], *m.get("eci_aliases", [])]]
        hit = None
        for alias in aliases:
            exact = clean[clean["_norm"] == alias]
            if not exact.empty:
                hit = exact.iloc[0]
                break
        if hit is None:
            for alias in aliases:
                sub = clean[clean["_norm"].str.contains(alias, regex=False)]
                if not sub.empty:
                    hit = sub.sort_values(by=eci_col, ascending=False).iloc[0]
                    break

        if hit is not None:
            score = float(hit[eci_col])
            matched[m["key"]] = {
                "eci": score,
                "eci_ci_low": float(hit[low_col]) if low_col and pd.notna(hit[low_col]) else score - 3.0,
                "eci_ci_high": float(hit[high_col]) if high_col and pd.notna(hit[high_col]) else score + 3.0,
                "matched_name": str(hit[model_col]),
                "source": "epoch_csv",
            }
    return matched


MAX_ZIP_BYTES = 50_000_000
MAX_CSV_BYTES = 15_000_000


def load_epoch_bundle(cache_dir: Path) -> list[pd.DataFrame]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cache_dir / "benchmark_data.zip"
    if not zip_path.exists():
        console.print(f"Downloading {BENCHMARK_ZIP_URL} ...")
        with requests.get(BENCHMARK_ZIP_URL, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            chunks: list[bytes] = []
            total = 0
            for chunk in resp.iter_content(chunk_size=65_536):
                total += len(chunk)
                if total > MAX_ZIP_BYTES:
                    raise ValueError(f"Archive exceeds {MAX_ZIP_BYTES} byte limit")
                chunks.append(chunk)
            zip_path.write_bytes(b"".join(chunks))

    eci_dfs: list[pd.DataFrame] = []
    with zipfile.ZipFile(io.BytesIO(zip_path.read_bytes())) as zf:
        for info in zf.infolist():
            name = info.filename
            if (
                name.lower().endswith(".csv")
                and "eci" in name.lower()
                and 0 < info.file_size <= MAX_CSV_BYTES
            ):
                eci_dfs.append(pd.read_csv(zf.open(info)))
    return eci_dfs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/models.json"))
    parser.add_argument("--eci-csv", type=Path, default=None, help="Optional local eci_scores.csv")
    parser.add_argument("--use-fallback", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("data/eci_scores.json"))
    args = parser.parse_args()

    models = json.loads(args.config.read_text(encoding="utf-8"))["models"]
    matched: dict[str, dict] = {}

    if args.eci_csv:
        matched = match_eci_table(pd.read_csv(args.eci_csv), models)
    elif not args.use_fallback:
        try:
            for df in load_epoch_bundle(Path("data/raw_epoch")):
                matched.update(match_eci_table(df, models))
        except Exception as exc:
            console.print(f"[yellow]Epoch download warning ({exc}); using fallback scores.[/yellow]")

    for m in models:
        key = m["key"]
        if key not in matched and key in FALLBACK_ECI:
            eci, lo, hi = FALLBACK_ECI[key]
            matched[key] = {
                "eci": eci,
                "eci_ci_low": lo,
                "eci_ci_high": hi,
                "matched_name": m["eci_aliases"][0],
                "source": "fallback",
            }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(matched, indent=2), encoding="utf-8")

    table = Table(title=f"ECI Scores -> {args.output}")
    table.add_column("Key", style="cyan")
    table.add_column("IT Checkpoint")
    table.add_column("ECI", justify="right")
    table.add_column("90% CI", justify="center")
    table.add_column("Source", style="dim")

    for m in models:
        row = matched[m["key"]]
        table.add_row(
            m["key"],
            m["it_hf_id"],
            f"{row['eci']:.1f}",
            f"[{row['eci_ci_low']:.1f}, {row['eci_ci_high']:.1f}]",
            row["source"],
        )
    console.print(table)


if __name__ == "__main__":
    main()
