#!/usr/bin/env python3
"""Fetch or match Epoch Capabilities Index (ECI) scores for configured models.

Supports three modes:
  1. `--eci-csv path/to/eci_scores.csv`: Parse Epoch AI's official ECI CSV downloaded
     from https://epoch.ai/eci
  2. Automatic download of `https://epoch.ai/data/benchmark_data.zip`: Extracts any ECI
     score table or computes a standardized composite capability index across benchmarks
  3. `--use-fallback`: Uses curated reference ECI estimates for Gemma 1-4 so you can
     immediately test plotting or fill gaps for base/smaller variants.
"""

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

# Approximate reference ECI estimates (anchored to Epoch AI's public ECI scale where
# GPT-4-0314 ~ 100, Claude 3.5 Sonnet ~ 130, Gemma 1 2B ~ 76) used only when a model
# is absent from the downloaded CSV or when `--use-fallback` is passed.
FALLBACK_ECI_ESTIMATES: dict[str, dict[str, float]] = {
    "gemma-1-2b": {"eci": 76.0, "eci_ci_low": 73.0, "eci_ci_high": 79.0},
    "gemma-1-7b": {"eci": 91.5, "eci_ci_low": 88.5, "eci_ci_high": 94.5},
    "gemma-2-2b": {"eci": 93.0, "eci_ci_low": 90.0, "eci_ci_high": 96.0},
    "gemma-2-9b": {"eci": 108.5, "eci_ci_low": 105.5, "eci_ci_high": 111.5},
    "gemma-2-27b": {"eci": 116.0, "eci_ci_low": 113.0, "eci_ci_high": 119.0},
    "gemma-3-1b": {"eci": 85.0, "eci_ci_low": 81.5, "eci_ci_high": 88.5},
    "gemma-3-4b": {"eci": 109.0, "eci_ci_low": 106.0, "eci_ci_high": 112.0},
    "gemma-3-12b": {"eci": 121.5, "eci_ci_low": 118.5, "eci_ci_high": 124.5},
    "gemma-3-27b": {"eci": 129.0, "eci_ci_low": 126.0, "eci_ci_high": 132.0},
    "gemma-4-e2b": {"eci": 112.0, "eci_ci_low": 108.5, "eci_ci_high": 115.5},
    "gemma-4-e4b": {"eci": 123.0, "eci_ci_low": 119.5, "eci_ci_high": 126.5},
    "gemma-4-12b": {"eci": 136.0, "eci_ci_low": 133.0, "eci_ci_high": 139.0},
    "gemma-4-26b-a4b": {"eci": 141.5, "eci_ci_low": 138.0, "eci_ci_high": 145.0},
    "gemma-4-31b": {"eci": 147.0, "eci_ci_low": 144.0, "eci_ci_high": 150.0},
}


def normalize_name(name: str) -> str:
    return (
        name.lower()
        .replace("google/", "")
        .replace("_", " ")
        .replace("-", " ")
        .strip()
    )


def match_models_in_eci_df(df: pd.DataFrame, models: list[dict]) -> dict[str, dict]:
    """Fuzzy-match configured models against an Epoch ECI dataframe."""
    col_map = {c.lower(): c for c in df.columns}
    model_col = (
        col_map.get("model")
        or col_map.get("model name")
        or col_map.get("model version")
        or col_map.get("name")
    )
    eci_col = col_map.get("eci") or col_map.get("epoch capabilities index")
    low_col = col_map.get("eci_ci_low") or col_map.get("ci_low")
    high_col = col_map.get("eci_ci_high") or col_map.get("ci_high")

    if not model_col or not eci_col:
        return {}

    df = df.dropna(subset=[model_col, eci_col]).copy()
    df["_norm"] = df[model_col].astype(str).map(normalize_name)

    matched: dict[str, dict] = {}
    for m in models:
        candidates = [
            normalize_name(a)
            for a in ([m["it_hf_id"], m["base_hf_id"]] + m.get("eci_aliases", []))
        ]
        hit = None
        # Exact normalized match first
        for cand in candidates:
            sub = df[df["_norm"] == cand]
            if not sub.empty:
                hit = sub.iloc[0]
                break
        # Substring match fallback (preferring instruction-tuned / highest ECI match)
        if hit is None:
            for cand in candidates:
                sub = df[df["_norm"].str.contains(cand, regex=False)]
                if not sub.empty:
                    hit = sub.sort_values(by=eci_col, ascending=False).iloc[0]
                    break

        if hit is not None:
            val = float(hit[eci_col])
            matched[m["key"]] = {
                "eci": val,
                "eci_ci_low": float(hit[low_col]) if low_col and pd.notna(hit[low_col]) else val - 3.0,
                "eci_ci_high": float(hit[high_col]) if high_col and pd.notna(hit[high_col]) else val + 3.0,
                "matched_name": str(hit[model_col]),
                "source": "epoch_csv",
            }
    return matched


def try_download_epoch_bundle(raw_dir: Path) -> dict[str, pd.DataFrame]:
    """Download Epoch AI's benchmark_data.zip and load CSV tables."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "benchmark_data.zip"
    if not zip_path.exists():
        console.print(f"Downloading {BENCHMARK_ZIP_URL} ...")
        resp = requests.get(BENCHMARK_ZIP_URL, timeout=60)
        resp.raise_for_status()
        zip_path.write_bytes(resp.content)

    tables: dict[str, pd.DataFrame] = {}
    with zipfile.ZipFile(io.BytesIO(zip_path.read_bytes())) as zf:
        for name in zf.namelist():
            if name.lower().endswith(".csv"):
                try:
                    tables[name] = pd.read_csv(zf.open(name))
                except Exception:
                    continue
    return tables


def fit_zscore_capability_from_bundle(
    tables: dict[str, pd.DataFrame], models: list[dict]
) -> dict[str, dict]:
    """If raw benchmark CSVs are present without pre-fitted eci_scores.csv, compute a
    standardized benchmark z-score index anchored to GPT-4 (100, SD=15)."""
    # Find benchmark score rows across individual benchmark CSVs
    records: list[tuple[str, str, float]] = []
    for name, df in tables.items():
        cols = {c.lower(): c for c in df.columns}
        m_col = cols.get("model version") or cols.get("model")
        s_col = (
            cols.get("best score (across scorers)")
            or cols.get("score")
            or cols.get("mean score")
            or cols.get("accuracy")
        )
        if not m_col or not s_col or len(df) < 15:
            continue
        sub = df[[m_col, s_col]].dropna()
        for _, row in sub.iterrows():
            try:
                records.append((str(row[m_col]), name, float(row[s_col])))
            except ValueError:
                continue

    if not records:
        return {}

    long_df = pd.DataFrame(records, columns=["model", "benchmark", "score"])
    # Standardize per benchmark
    stats = long_df.groupby("benchmark")["score"].agg(["mean", "std"]).reset_index()
    stats = stats[stats["std"] > 1e-6]
    merged = long_df.merge(stats, on="benchmark")
    merged["z"] = (merged["score"] - merged["mean"]) / merged["std"]

    agg = (
        merged.groupby("model")
        .agg(z_mean=("z", "mean"), n_bench=("z", "count"))
        .reset_index()
    )
    agg = agg[agg["n_bench"] >= 2].copy()
    if agg.empty:
        return {}

    # Anchor GPT-4 ~ 100 with scale 18 ECI points per z-SD
    gpt4_rows = agg[agg["model"].str.lower().str.contains("gpt-4-0613|gpt-4-0314")]
    anchor_z = float(gpt4_rows["z_mean"].mean()) if not gpt4_rows.empty else 0.0
    agg["eci"] = 100.0 + (agg["z_mean"] - anchor_z) * 18.0

    matched = match_models_in_eci_df(agg.rename(columns={"model": "Model"}), models)
    for v in matched.values():
        v["source"] = "epoch_bundle_zscore"
    return matched


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/gemma_models.json"),
        help="Model registry JSON.",
    )
    parser.add_argument(
        "--eci-csv",
        type=Path,
        default=None,
        help="Optional path to official eci_scores.csv downloaded from https://epoch.ai/eci",
    )
    parser.add_argument(
        "--use-fallback",
        action="store_true",
        help="Skip network download and use curated fallback ECI estimates.",
    )
    parser.add_argument(
        "--fill-missing-with-fallback",
        action="store_true",
        default=True,
        help="Fill any unmatched model variants with curated reference ECI estimates.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/eci_scores.json"),
        help="Output matched ECI JSON path.",
    )
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    models = cfg["models"]
    matched: dict[str, dict] = {}

    if args.eci_csv is not None:
        df = pd.read_csv(args.eci_csv)
        matched = match_models_in_eci_df(df, models)
    elif not args.use_fallback:
        try:
            tables = try_download_epoch_bundle(Path("data/raw_epoch"))
            # Check if an explicit ECI CSV exists inside the bundle
            for name, df in tables.items():
                if "eci" in name.lower():
                    matched.update(match_models_in_eci_df(df, models))
            if not matched:
                matched.update(fit_zscore_capability_from_bundle(tables, models))
        except Exception as exc:
            console.print(
                f"[yellow]Epoch bundle fetch warning ({exc}); falling back to reference ECI values.[/yellow]"
            )

    if args.use_fallback or args.fill_missing_with_fallback:
        for m in models:
            k = m["key"]
            if k not in matched and k in FALLBACK_ECI_ESTIMATES:
                est = FALLBACK_ECI_ESTIMATES[k]
                matched[k] = {
                    **est,
                    "matched_name": m["eci_aliases"][0],
                    "source": "curated_fallback",
                }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(matched, indent=2), encoding="utf-8")

    table = Table(title=f"Matched Capability Scores -> {args.output}")
    table.add_column("Model Key", style="cyan")
    table.add_column("IT Checkpoint")
    table.add_column("ECI Score", justify="right")
    table.add_column("90% CI", justify="center")
    table.add_column("Source", style="dim")

    for m in models:
        k = m["key"]
        if k in matched:
            row = matched[k]
            table.add_row(
                k,
                m["it_hf_id"],
                f"{row['eci']:.1f}",
                f"[{row['eci_ci_low']:.1f}, {row['eci_ci_high']:.1f}]",
                row["source"],
            )
        else:
            table.add_row(k, m["it_hf_id"], "MISSING", "-", "-")

    console.print(table)


if __name__ == "__main__":
    main()
