#!/usr/bin/env python3
"""Generate clean, non-overlapping frontier plots (`scripts/plot.py`).

Outputs four high-DPI charts in `plots/`:
  1. `1_openai_loss_trajectory.png`: Held-out BPB & nats/byte over release date
  2. `2_scaling_pareto_frontier.png`: Held-out BPB vs. active parameters across generations
  3. `3_anthropic_eci_vs_loss.png`: Epoch Capabilities Index (ECI) vs. base pretraining loss
  4. `4_domain_bpb_breakdown.png`: Per-domain compression (`arxiv`, `code`, `wikipedia`)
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
from matplotlib.lines import Line2D
from rich.console import Console

console = Console()

FAMILY_PALETTE = {
    "Gemma 1": "#475569",  # Slate
    "Gemma 2": "#2563eb",  # Royal Blue
    "Gemma 3": "#7c3aed",  # Violet
    "Gemma 4": "#dc2626",  # Crimson
    "Qwen 2.5": "#0d9488", # Teal
    "Qwen 3": "#10b981",   # Emerald
    "Qwen 3.5": "#047857", # Deep Emerald
    "OLMo 2": "#d97706",   # Amber
}


def color_of(family: str) -> str:
    return FAMILY_PALETTE.get(family, "#64748b")


def short_label(row: pd.Series) -> str:
    fam = str(row["family"])
    if fam.startswith("Gemma "):
        return f"G{fam.split()[1]}-{row['size_label']}"
    if fam.startswith("Qwen "):
        return f"Q{fam.split()[1]}-{row['size_label']}"
    if fam.startswith("OLMo "):
        return f"OLMo2-{row['size_label']}"
    return str(row["key"])


def load_data(results_path: Path, eci_path: Path) -> pd.DataFrame:
    if not results_path.exists():
        raise SystemExit(f"Missing {results_path}. Run `scripts/eval.py` first.")

    rows = [
        json.loads(line)
        for line in results_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    df = pd.DataFrame(rows)
    df = df[df["variant"] == "base"].copy()
    df["release_dt"] = pd.to_datetime(df["release_date"])

    if eci_path.exists():
        eci_map = json.loads(eci_path.read_text(encoding="utf-8"))
        for col in ("eci", "eci_ci_low", "eci_ci_high"):
            df[col] = df["key"].map(lambda k, c=col: eci_map.get(k, {}).get(c, np.nan))
    else:
        df["eci"] = np.nan
        df["eci_ci_low"] = np.nan
        df["eci_ci_high"] = np.nan

    return df.sort_values(["generation", "active_params_b"]).reset_index(drop=True)


def style_axes(ax: plt.Axes, subtitle: str | None = None) -> None:
    ax.set_facecolor("#fafafa")
    ax.grid(True, linestyle="--", alpha=0.45, color="#cbd5e1", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94a3b8")
    ax.spines["bottom"].set_color("#94a3b8")
    if subtitle:
        ax.text(
            0.0,
            1.02,
            subtitle,
            transform=ax.transAxes,
            fontsize=9.5,
            color="#64748b",
        )


def annotate_smart(
    ax: plt.Axes,
    xs: list[float],
    ys: list[float],
    labels: list[str],
    colors: list[str],
) -> None:
    """Place scatter labels in display pixel space with DPI-aware collision repulsion."""
    ax.figure.canvas.draw()
    scale = ax.figure.dpi / 100.0
    pts_px = ax.transData.transform(np.column_stack([xs, ys]))
    n = len(labels)

    # Initial offset alternating right/left for tightly clustered points
    lbl_px = pts_px.copy()
    order = np.argsort(pts_px[:, 1])
    for rank, idx in enumerate(order):
        lbl_px[idx, 0] += 36.0 * scale
        lbl_px[idx, 1] += (12.0 if rank % 2 == 0 else -12.0) * scale

    bbox = ax.get_window_extent()
    pad_x, pad_y = 68.0 * scale, 28.0 * scale
    box_h = 24.0 * scale

    # Width proportional to label character count
    widths = np.array([(max(len(s), 5) * 6.8 + 16.0) * scale for s in labels])

    for _ in range(300):
        # Pairwise label-label bounding-box repulsion
        for i in range(n):
            for j in range(i + 1, n):
                min_w = 0.5 * (widths[i] + widths[j]) + 8.0 * scale
                dx = lbl_px[i, 0] - lbl_px[j, 0]
                dy = lbl_px[i, 1] - lbl_px[j, 1]
                if abs(dx) < min_w and abs(dy) < box_h:
                    overlap_y = box_h - abs(dy)
                    overlap_x = min_w - abs(dx)
                    sign_y = 1.0 if (dy > 0 or (dy == 0 and i > j)) else -1.0
                    sign_x = 1.0 if (dx > 0 or (dx == 0 and i % 2 == 0)) else -1.0
                    lbl_px[i, 1] += overlap_y * 0.42 * sign_y
                    lbl_px[j, 1] -= overlap_y * 0.42 * sign_y
                    lbl_px[i, 0] += overlap_x * 0.08 * sign_x
                    lbl_px[j, 0] -= overlap_x * 0.08 * sign_x

        # Repel labels from all scatter markers + gentle spring toward anchor
        marker_r = 26.0 * scale
        for i in range(n):
            for j in range(n):
                dx = lbl_px[i, 0] - pts_px[j, 0]
                dy = lbl_px[i, 1] - pts_px[j, 1]
                if abs(dx) < 0.5 * widths[i] + 10.0 * scale and abs(dy) < 0.65 * box_h:
                    dist = max(math.hypot(dx, dy), 1e-3)
                    lbl_px[i, 0] += (dx / dist) * 6.0 * scale
                    lbl_px[i, 1] += (dy / dist) * 6.0 * scale
                elif math.hypot(dx, dy) < marker_r:
                    dist = max(math.hypot(dx, dy), 1e-3)
                    lbl_px[i, 0] += (dx / dist) * (marker_r - dist) * 0.4
                    lbl_px[i, 1] += (dy / dist) * (marker_r - dist) * 0.4

            target_x = pts_px[i, 0] + 42.0 * scale
            if target_x > bbox.x1 - pad_x:
                target_x = pts_px[i, 0] - 46.0 * scale
            lbl_px[i, 0] += (target_x - lbl_px[i, 0]) * 0.04
            lbl_px[i, 1] += (pts_px[i, 1] - lbl_px[i, 1]) * 0.02

            half_w = 0.5 * widths[i] + 6.0 * scale
            lbl_px[i, 0] = np.clip(lbl_px[i, 0], bbox.x0 + half_w, bbox.x1 - half_w)
            lbl_px[i, 1] = np.clip(lbl_px[i, 1], bbox.y0 + pad_y, bbox.y1 - pad_y)

    inv = ax.transData.inverted()
    lbl_data = inv.transform(lbl_px)

    for i in range(n):
        dist_px = math.hypot(lbl_px[i, 0] - pts_px[i, 0], lbl_px[i, 1] - pts_px[i, 1])
        arrow = (
            dict(arrowstyle="-", color="#94a3b8", lw=0.85, shrinkA=2, shrinkB=5)
            if dist_px > 24.0 * scale
            else None
        )
        ax.annotate(
            labels[i],
            xy=(xs[i], ys[i]),
            xytext=(lbl_data[i, 0], lbl_data[i, 1]),
            textcoords="data",
            fontsize=8.5,
            fontweight="bold",
            color=colors[i],
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#e2e8f0", lw=0.5, alpha=0.90),
            arrowprops=arrow,
            zorder=6,
        )


def plot_openai_trajectory(df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot 1: OpenAI-style held-out loss trajectory over release date."""
    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=220)
    style_axes(
        ax,
        "Post-June-2026 STEM, GitHub code, and Wikipedia corpus · 4,096-token sliding window",
    )

    # Best (frontier) model per release date
    frontier = (
        df.sort_values("bits_per_byte")
        .groupby("release_dt", as_index=False)
        .first()
        .sort_values("release_dt")
    )
    # Keep running minimum (cumulative Pareto frontier over time)
    frontier["running_min"] = frontier["bits_per_byte"].cummin()
    ax.plot(
        frontier["release_dt"],
        frontier["running_min"],
        color="#0f172a",
        linewidth=2.2,
        linestyle="-",
        alpha=0.8,
        label="Open-Weight Frontier (Running Min BPB)",
        zorder=2,
    )

    xs_num = mdates.date2num(df["release_dt"]).tolist()
    ys = df["bits_per_byte"].tolist()
    colors = [color_of(f) for f in df["family"]]
    labels = [short_label(r) for _, r in df.iterrows()]

    for i, (_, r) in enumerate(df.iterrows()):
        ax.scatter(
            xs_num[i],
            ys[i],
            color=colors[i],
            marker="D" if r["is_moe"] else "o",
            s=85,
            edgecolors="white",
            linewidth=1.0,
            zorder=4,
        )

    ax.margins(x=0.10, y=0.14)
    ax.xaxis_date()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    annotate_smart(ax, xs_num, ys, labels, colors)

    ax.set_title(
        "Pretraining Compression Trajectory Across Open-Weight Families (OpenAI-Style)",
        fontsize=13.5,
        fontweight="bold",
        loc="left",
        pad=24,
    )
    ax.set_xlabel("Release Date", fontsize=11, labelpad=8)
    ax.set_ylabel("Held-Out Cross-Entropy Loss (Bits per UTF-8 Byte ↓)", fontsize=11)

    sec = ax.secondary_yaxis(
        "right",
        functions=(lambda bpb: bpb * math.log(2), lambda nats: nats / math.log(2)),
    )
    sec.set_ylabel("Log-Perplexity (Nats per UTF-8 Byte ↓)", fontsize=10.5, color="#475569")
    sec.spines["right"].set_color("#94a3b8")

    present_fams = list(dict.fromkeys(df["family"]))
    legend_handles = [
        Line2D([0], [0], color="#0f172a", lw=2.2, label="Open-Weight Frontier"),
        *[
            Line2D([0], [0], marker="o", color="w", markerfacecolor=color_of(fam), markersize=8, label=fam)
            for fam in present_fams
        ],
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#64748b", markersize=7.5, label="MoE Model"),
    ]
    ax.legend(handles=legend_handles, frameon=True, facecolor="white", framealpha=0.92, loc="upper right", fontsize=9)

    fig.tight_layout()
    out = out_dir / "1_openai_loss_trajectory.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_scaling_frontier(df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot 2: Loss vs. active parameter count (log scale) across generations."""
    fig, ax = plt.subplots(figsize=(10.2, 6.2), dpi=220)
    style_axes(
        ax,
        "Dense scaling curves connected by generation · Diamond marker indicates Mixture-of-Experts (26B total / 4B active)",
    )

    for fam in dict.fromkeys(df["family"]):
        grp = df[df["family"] == fam]
        color = color_of(fam)
        dense = grp[~grp["is_moe"]].sort_values("active_params_b")
        if len(dense) >= 2:
            ax.plot(
                dense["active_params_b"],
                dense["bits_per_byte"],
                color=color,
                linewidth=2.1,
                alpha=0.82,
                label=fam,
                zorder=2,
            )
        else:
            ax.scatter([], [], color=color, label=fam)

    ax.set_xscale("log")
    xs = df["active_params_b"].tolist()
    ys = df["bits_per_byte"].tolist()
    colors = [color_of(f) for f in df["family"]]
    labels = [
        f"{short_label(r)} (MoE)" if r["is_moe"] else short_label(r)
        for _, r in df.iterrows()
    ]

    for i, (_, r) in enumerate(df.iterrows()):
        ax.scatter(
            xs[i],
            ys[i],
            color=colors[i],
            marker="D" if r["is_moe"] else "o",
            s=90,
            edgecolors="white",
            linewidth=1.0,
            zorder=4,
        )

    ax.set_xticks([1, 2, 4, 8, 12, 27, 31])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.margins(x=0.12, y=0.14)
    annotate_smart(ax, xs, ys, labels, colors)

    ax.set_title(
        "Pretraining Scaling Frontier: Loss vs. Active Parameters",
        fontsize=13.5,
        fontweight="bold",
        loc="left",
        pad=24,
    )
    ax.set_xlabel("Active Parameters (Billions, Log Scale)", fontsize=11, labelpad=8)
    ax.set_ylabel("Held-Out Loss (Bits per UTF-8 Byte ↓)", fontsize=11)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper right", fontsize=9.5)

    fig.tight_layout()
    out = out_dir / "2_scaling_pareto_frontier.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_anthropic_eci_vs_loss(df: pd.DataFrame, out_dir: Path) -> Path | None:
    """Plot 3: Anthropic-style Downstream Capabilities (ECI) vs. Base Pretraining Loss."""
    sub = df.dropna(subset=["eci"]).copy()
    if sub.empty:
        return None

    fig, ax = plt.subplots(figsize=(10.5, 6.4), dpi=220)
    style_axes(
        ax,
        "X-axis inverted so better (lower) base loss moves right → · Vertical shifts reflect distillation & post-training RL",
    )

    # Overall OLS reference line
    if len(sub) >= 2 and sub["bits_per_byte"].nunique() >= 2:
        slope, intercept = np.polyfit(sub["bits_per_byte"], sub["eci"], 1)
        corr = float(np.corrcoef(sub["bits_per_byte"], sub["eci"])[0, 1])
        x_grid = np.linspace(sub["bits_per_byte"].min() * 0.97, sub["bits_per_byte"].max() * 1.03, 100)
        ax.plot(
            x_grid,
            slope * x_grid + intercept,
            linestyle="--",
            color="#94a3b8",
            linewidth=1.5,
            label=f"Overall OLS Fit (r = {corr:.2f})",
            zorder=1,
        )

    for fam in dict.fromkeys(sub["family"]):
        grp = sub[sub["family"] == fam]
        color = color_of(fam)
        ordered = grp[~grp["is_moe"]].sort_values("active_params_b")
        if len(ordered) >= 2:
            ax.plot(
                ordered["bits_per_byte"],
                ordered["eci"],
                color=color,
                linewidth=1.6,
                alpha=0.55,
                zorder=2,
            )

        yerr_low = (grp["eci"] - grp["eci_ci_low"]).clip(lower=0).fillna(0)
        yerr_high = (grp["eci_ci_high"] - grp["eci"]).clip(lower=0).fillna(0)
        ax.errorbar(
            grp["bits_per_byte"],
            grp["eci"],
            yerr=[yerr_low, yerr_high],
            fmt="none",
            ecolor=color,
            elinewidth=1.0,
            capsize=2.5,
            alpha=0.55,
            zorder=3,
        )

        for _, r in grp.iterrows():
            ax.scatter(
                r["bits_per_byte"],
                r["eci"],
                color=color,
                marker="D" if r["is_moe"] else "o",
                s=85,
                edgecolors="white",
                linewidth=1.0,
                zorder=4,
            )
        ax.scatter([], [], color=color, s=70, label=fam)

    ax.margins(x=0.10, y=0.12)
    ax.invert_xaxis()

    xs = sub["bits_per_byte"].tolist()
    ys = sub["eci"].tolist()
    colors = [color_of(f) for f in sub["family"]]
    labels = [short_label(r) for _, r in sub.iterrows()]
    annotate_smart(ax, xs, ys, labels, colors)

    ax.set_title(
        "Downstream Capabilities (ECI) vs. Base Pretraining Loss (Anthropic-Style)",
        fontsize=13.5,
        fontweight="bold",
        loc="left",
        pad=24,
    )
    ax.set_xlabel("Base Pretrained Model Loss (Bits per UTF-8 Byte — Better to the Right →)", fontsize=11, labelpad=8)
    ax.set_ylabel("Epoch Capabilities Index (ECI ↑)", fontsize=11)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper left", fontsize=9.5)

    fig.tight_layout()
    out = out_dir / "3_anthropic_eci_vs_loss.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_domain_breakdown(df: pd.DataFrame, out_dir: Path) -> Path | None:
    """Plot 4: Per-domain BPB comparison across models."""
    domains = sorted({d for dmap in df["domain_bpb"].dropna() for d in dmap})
    if len(domains) < 2:
        return None

    fig, ax = plt.subplots(figsize=(max(10.5, len(df) * 0.78), 5.8), dpi=220)
    style_axes(ax, "Lower Bits/Byte indicates stronger next-token compression on held-out post-June-2026 text")

    domain_meta = {
        "arxiv": ("ArXiv (STEM / Math)", "#2563eb"),
        "code": ("GitHub Code", "#16a34a"),
        "wikipedia": ("Wikipedia Prose", "#d97706"),
    }

    x = np.arange(len(df))
    width = 0.78 / len(domains)

    for idx, dom in enumerate(domains):
        label, color = domain_meta.get(dom, (dom.capitalize(), "#64748b"))
        vals = [r["domain_bpb"].get(dom, np.nan) for _, r in df.iterrows()]
        offset = (idx - (len(domains) - 1) / 2) * width
        ax.bar(x + offset, vals, width=width * 0.92, label=label, color=color, alpha=0.88, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels([short_label(r) for _, r in df.iterrows()], rotation=30, ha="right", fontsize=9.5)
    ax.set_ylabel("Held-Out Loss (Bits per UTF-8 Byte ↓)", fontsize=11)
    ax.set_title(
        "Held-Out Compression by Domain Across Gemma Generations",
        fontsize=13.5,
        fontweight="bold",
        loc="left",
        pad=24,
    )
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper right", fontsize=9.5)

    fig.tight_layout()
    out = out_dir / "4_domain_bpb_breakdown.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/perplexity_results.jsonl"))
    parser.add_argument("--eci", type=Path, default=Path("data/eci_scores.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("plots"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = load_data(args.results, args.eci)

    paths = [
        plot_openai_trajectory(df, args.out_dir),
        plot_scaling_frontier(df, args.out_dir),
    ]
    if p3 := plot_anthropic_eci_vs_loss(df, args.out_dir):
        paths.append(p3)
    if p4 := plot_domain_breakdown(df, args.out_dir):
        paths.append(p4)

    console.print("[bold green]Saved plots:[/bold green]")
    for p in paths:
        console.print(f"  - {p}")


if __name__ == "__main__":
    main()
