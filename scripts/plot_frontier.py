#!/usr/bin/env python3
"""Generate OpenAI- and Anthropic-style perplexity vs. capability plots.

Produces up to four figures in `plots/`:
  1. `1_openai_loss_trajectory.png`: Held-out BPB & nats/byte over release date
  2. `2_scaling_pareto_frontier.png`: Held-out BPB vs. log active parameters by generation
  3. `3_anthropic_eci_vs_loss.png`: Epoch Capabilities Index (ECI) vs. base pretraining loss
  4. `4_domain_bpb_breakdown.png`: Per-domain BPB (ArXiv STEM, GitHub Code, Wikipedia)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rich.console import Console

console = Console()

GEN_COLORS = {
    0: "#6b7280",
    1: "#64748b",  # Gemma 1 - slate
    2: "#2563eb",  # Gemma 2 - blue
    3: "#7c3aed",  # Gemma 3 - violet
    4: "#dc2626",  # Gemma 4 - crimson
}


def load_dataframe(results_path: Path, eci_path: Path) -> pd.DataFrame:
    if not results_path.exists():
        raise SystemExit(
            f"Results file not found at {results_path}. Run eval_perplexity.py first."
        )

    rows = [
        json.loads(line)
        for line in results_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    df = pd.DataFrame(rows)
    df = df[df["variant"] == "base"].copy()
    if df.empty:
        raise SystemExit("No base-model perplexity rows found in results file.")

    df["release_dt"] = pd.to_datetime(df["release_date"])

    if eci_path.exists():
        eci_map = json.loads(eci_path.read_text(encoding="utf-8"))
        df["eci"] = df["key"].map(lambda k: eci_map.get(k, {}).get("eci", np.nan))
        df["eci_ci_low"] = df["key"].map(
            lambda k: eci_map.get(k, {}).get("eci_ci_low", np.nan)
        )
        df["eci_ci_high"] = df["key"].map(
            lambda k: eci_map.get(k, {}).get("eci_ci_high", np.nan)
        )
    else:
        df["eci"] = np.nan
        df["eci_ci_low"] = np.nan
        df["eci_ci_high"] = np.nan

    return df.sort_values(["generation", "active_params_b"]).reset_index(drop=True)


def style_axes(ax: plt.Axes) -> None:
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_openai_trajectory(df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot 1: OpenAI-style held-out pretraining loss trajectory over time."""
    fig, ax = plt.subplots(figsize=(9.5, 5.8), dpi=200)
    style_axes(ax)

    # Assign size tiers for clean trajectory lines across generations
    def tier_of(p: float) -> str:
        if p <= 5.0:
            return "Small (1B–4.5B active)"
        if p <= 14.0:
            return "Medium (7B–12B)"
        return "Large (27B–31B)"

    df = df.copy()
    df["tier"] = df["active_params_b"].map(tier_of)
    tier_styles = {
        "Small (1B–4.5B active)": ("#64748b", ":"),
        "Medium (7B–12B)": ("#2563eb", "--"),
        "Large (27B–31B)": ("#dc2626", "-"),
    }

    for tier, (color, ls) in tier_styles.items():
        sub = df[df["tier"] == tier].sort_values("release_dt")
        if sub.empty:
            continue
        # Connect best (lowest BPB) model per release date within tier
        best_per_date = sub.groupby("release_dt", as_index=False).first()
        for dt, grp in sub.groupby("release_dt"):
            idx_min = grp["bits_per_byte"].idxmin()
            best_per_date.loc[best_per_date["release_dt"] == dt, "bits_per_byte"] = grp.loc[
                idx_min, "bits_per_byte"
            ]
        ax.plot(
            best_per_date["release_dt"],
            best_per_date["bits_per_byte"],
            linestyle=ls,
            color=color,
            linewidth=2.0,
            alpha=0.75,
            label=tier,
        )

    for _, r in df.iterrows():
        c = GEN_COLORS.get(int(r["generation"]), "#374151")
        marker = "D" if r.get("is_moe") else "o"
        ax.scatter(
            r["release_dt"],
            r["bits_per_byte"],
            color=c,
            marker=marker,
            s=75,
            zorder=4,
            edgecolors="white",
            linewidth=0.8,
        )
        ax.annotate(
            f"{r['family'].replace('Gemma ', 'G')}-{r['size_label']}",
            (r["release_dt"], r["bits_per_byte"]),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=8.5,
            alpha=0.9,
        )

    ax.set_title(
        "Held-Out Pretraining Loss Trajectory Over Time (OpenAI-Style)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Model Release Date", fontsize=11)
    ax.set_ylabel("Held-Out Cross-Entropy Loss (Bits per UTF-8 Byte ↓)", fontsize=11)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    # Secondary right axis in nats/byte (matching OpenAI's log-perplexity units)
    secax = ax.secondary_yaxis(
        "right",
        functions=(lambda bpb: bpb * math.log(2), lambda nats: nats / math.log(2)),
    )
    secax.set_ylabel("Log-Perplexity (Nats per UTF-8 Byte ↓)", fontsize=10.5, color="#4b5563")

    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper right")
    fig.tight_layout()
    out_path = out_dir / "1_openai_loss_trajectory.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_scaling_frontier(df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot 2: Generational Pareto shift (BPB vs. Active Parameters)."""
    sub = df[df["active_params_b"] > 0].copy()
    if sub.empty:
        sub = df.copy()
        sub["active_params_b"] = 1.0

    fig, ax = plt.subplots(figsize=(8.8, 5.6), dpi=200)
    style_axes(ax)

    for gen, grp in sub.groupby("generation"):
        color = GEN_COLORS.get(int(gen), "#374151")
        label = grp["family"].iloc[0]
        dense = grp[~grp["is_moe"]].sort_values("active_params_b")
        if len(dense) >= 2:
            ax.plot(
                dense["active_params_b"],
                dense["bits_per_byte"],
                color=color,
                linewidth=2.0,
                alpha=0.8,
                label=label,
            )
        else:
            ax.scatter([], [], color=color, label=label)

        for _, r in grp.iterrows():
            marker = "D" if r.get("is_moe") else "o"
            ax.scatter(
                r["active_params_b"],
                r["bits_per_byte"],
                color=color,
                marker=marker,
                s=85,
                zorder=4,
                edgecolors="white",
                linewidth=0.8,
            )
            tag = f"{r['size_label']} (MoE)" if r.get("is_moe") else r["size_label"]
            ax.annotate(
                tag,
                (r["active_params_b"], r["bits_per_byte"]),
                xytext=(6, 4),
                textcoords="offset points",
                fontsize=8.5,
            )

    ax.set_xscale("log")
    ax.set_xticks([1, 2, 4, 8, 12, 27])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_title(
        "Pretraining Scaling Frontier Across Generations",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Active Parameters (Billions, Log Scale)", fontsize=11)
    ax.set_ylabel("Held-Out Loss (Bits per UTF-8 Byte ↓)", fontsize=11)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9)
    fig.tight_layout()
    out_path = out_dir / "2_scaling_pareto_frontier.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_anthropic_eci_vs_loss(df: pd.DataFrame, out_dir: Path) -> Path | None:
    """Plot 3: Anthropic-style Downstream Capabilities (ECI) vs. Base Pretraining Loss."""
    sub = df.dropna(subset=["eci"]).copy()
    if sub.empty:
        return None

    fig, ax = plt.subplots(figsize=(9.2, 5.8), dpi=200)
    style_axes(ax)

    # Fit a baseline linear trend on earlier generations (gen <= 2) once >= 4 points exist
    # across sizes, otherwise fit the overall OLS trend across all evaluated models.
    baseline_pool = sub[sub["generation"] <= 2]
    fit_df = baseline_pool if len(baseline_pool) >= 4 else sub
    if len(fit_df) >= 2 and fit_df["bits_per_byte"].nunique() >= 2:
        slope, intercept = np.polyfit(fit_df["bits_per_byte"], fit_df["eci"], 1)
        corr = float(np.corrcoef(fit_df["bits_per_byte"], fit_df["eci"])[0, 1])
        xs = np.linspace(sub["bits_per_byte"].min() * 0.98, sub["bits_per_byte"].max() * 1.02, 100)
        fit_label = (
            f"Gemma 1–2 Scaling Trend (r = {corr:.2f})"
            if len(baseline_pool) >= 4
            else f"OLS Loss–Capability Trend (r = {corr:.2f})"
        )
        ax.plot(
            xs,
            slope * xs + intercept,
            linestyle="--",
            color="#9ca3af",
            linewidth=1.6,
            label=fit_label,
        )

    for gen, grp in sub.groupby("generation"):
        color = GEN_COLORS.get(int(gen), "#374151")
        label = grp["family"].iloc[0]
        yerr_low = (grp["eci"] - grp["eci_ci_low"]).clip(lower=0).fillna(0)
        yerr_high = (grp["eci_ci_high"] - grp["eci"]).clip(lower=0).fillna(0)
        ax.errorbar(
            grp["bits_per_byte"],
            grp["eci"],
            yerr=[yerr_low, yerr_high],
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=1.1,
            capsize=3,
            markersize=7.5,
            alpha=0.9,
            label=label,
        )
        for _, r in grp.iterrows():
            ax.annotate(
                f"{r['family'].replace('Gemma ', 'G')}-{r['size_label']}",
                (r["bits_per_byte"], r["eci"]),
                xytext=(6, 4),
                textcoords="offset points",
                fontsize=8.5,
            )

    # Invert X-axis so lower (better) pretraining loss progresses left -> right
    ax.invert_xaxis()
    ax.set_title(
        "Downstream Capabilities (ECI) vs. Base Pretraining Loss (Anthropic-Style)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel(
        "Base Model Held-Out Loss (Bits per Byte — Lower / Better to the Right →)",
        fontsize=11,
    )
    ax.set_ylabel("Epoch Capabilities Index (ECI ↑)", fontsize=11)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper left")
    fig.tight_layout()
    out_path = out_dir / "3_anthropic_eci_vs_loss.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_domain_breakdown(df: pd.DataFrame, out_dir: Path) -> Path | None:
    """Plot 4: Per-domain BPB comparison across models."""
    domains = sorted(
        {dom for dmap in df["domain_bpb"].dropna() for dom in dmap.keys()}
    )
    if len(domains) < 2:
        return None

    fig, ax = plt.subplots(figsize=(10.0, 5.4), dpi=200)
    style_axes(ax)

    x = np.arange(len(df))
    width = 0.8 / len(domains)
    palette = ["#2563eb", "#16a34a", "#d97706", "#7c3aed"]

    for idx, dom in enumerate(domains):
        vals = [row["domain_bpb"].get(dom, np.nan) for _, row in df.iterrows()]
        offset = (idx - (len(domains) - 1) / 2) * width
        ax.bar(
            x + offset,
            vals,
            width=width * 0.92,
            label=dom.capitalize(),
            color=palette[idx % len(palette)],
            alpha=0.88,
        )

    labels = [
        f"{r['family'].replace('Gemma ', 'G')}-{r['size_label']}"
        for _, r in df.iterrows()
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Bits per UTF-8 Byte (↓)", fontsize=11)
    ax.set_title(
        "Held-Out Compression by Domain (STEM ArXiv vs. Code vs. Prose)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.legend(frameon=True, facecolor="white", framealpha=0.9)
    fig.tight_layout()
    out_path = out_dir / "4_domain_bpb_breakdown.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("results/perplexity_results.jsonl"),
        help="Path to perplexity evaluation JSONL.",
    )
    parser.add_argument(
        "--eci",
        type=Path,
        default=Path("data/eci_scores.json"),
        help="Path to matched ECI JSON.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("plots"),
        help="Directory to write generated PNG charts.",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = load_dataframe(args.results, args.eci)

    generated: list[Path] = []
    generated.append(plot_openai_trajectory(df, args.out_dir))
    generated.append(plot_scaling_frontier(df, args.out_dir))

    p3 = plot_anthropic_eci_vs_loss(df, args.out_dir)
    if p3:
        generated.append(p3)

    p4 = plot_domain_breakdown(df, args.out_dir)
    if p4:
        generated.append(p4)

    console.print("[bold green]Generated plots:[/bold green]")
    for p in generated:
        console.print(f"  - {p}")


if __name__ == "__main__":
    main()
