"""Smoke tests for byte-normalized sliding-window perplexity and frontier plotting."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import torch
from transformers import GPT2Config, GPT2LMHeadModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_sliding_window_exact_token_count() -> None:
    """Verify strided sliding window scores every token after index 0 exactly once."""
    cfg = GPT2Config(
        vocab_size=128,
        n_positions=64,
        n_embd=32,
        n_layer=2,
        n_head=2,
    )
    model = GPT2LMHeadModel(cfg).eval()

    # Create a 90-token sequence (> n_positions=64)
    torch.manual_seed(0)
    token_ids = torch.randint(1, 120, (1, 90), dtype=torch.long)
    seq_len = token_ids.size(1)

    max_length = 40
    stride = 20
    prev_end = 0
    scored_tokens = 0
    total_nll = 0.0

    for begin in range(0, seq_len, stride):
        end = min(begin + max_length, seq_len)
        trg_len = end - prev_end
        chunk = token_ids[:, begin:end]
        targets = chunk.clone()
        targets[:, :-trg_len] = -100

        with torch.inference_mode():
            out = model(input_ids=chunk, labels=targets)
            valid = int((targets[:, 1:] != -100).sum().item())
            total_nll += float(out.loss.item()) * valid
            scored_tokens += valid

        prev_end = end
        if end == seq_len:
            break

    # With 90 tokens (including BOS at index 0), tokens 1..89 (89 tokens) must be scored
    assert scored_tokens == 89
    assert math.isfinite(total_nll) and total_nll > 0


def test_plotting_pipeline(tmp_path: Path) -> None:
    """Verify all 4 frontier charts render cleanly on synthetic results."""
    results_file = tmp_path / "results.jsonl"
    eci_file = tmp_path / "eci.json"
    plots_dir = tmp_path / "plots"

    sample_rows = [
        {
            "key": "gemma-1-2b",
            "variant": "base",
            "family": "Gemma 1",
            "generation": 1,
            "size_label": "2B",
            "total_params_b": 2.51,
            "active_params_b": 2.51,
            "is_moe": False,
            "release_date": "2024-02-21",
            "bits_per_byte": 1.12,
            "nats_per_byte": 1.12 * math.log(2),
            "domain_bpb": {"arxiv": 1.05, "code": 0.98, "wikipedia": 1.33},
        },
        {
            "key": "gemma-2-9b",
            "variant": "base",
            "family": "Gemma 2",
            "generation": 2,
            "size_label": "9B",
            "total_params_b": 9.24,
            "active_params_b": 9.24,
            "is_moe": False,
            "release_date": "2024-06-27",
            "bits_per_byte": 0.96,
            "nats_per_byte": 0.96 * math.log(2),
            "domain_bpb": {"arxiv": 0.90, "code": 0.84, "wikipedia": 1.14},
        },
        {
            "key": "gemma-3-12b",
            "variant": "base",
            "family": "Gemma 3",
            "generation": 3,
            "size_label": "12B",
            "total_params_b": 12.2,
            "active_params_b": 11.8,
            "is_moe": False,
            "release_date": "2025-03-12",
            "bits_per_byte": 0.89,
            "nats_per_byte": 0.89 * math.log(2),
            "domain_bpb": {"arxiv": 0.82, "code": 0.77, "wikipedia": 1.08},
        },
        {
            "key": "gemma-4-26b-a4b",
            "variant": "base",
            "family": "Gemma 4",
            "generation": 4,
            "size_label": "26B-A4B",
            "total_params_b": 26.0,
            "active_params_b": 4.0,
            "is_moe": True,
            "release_date": "2026-04-02",
            "bits_per_byte": 0.83,
            "nats_per_byte": 0.83 * math.log(2),
            "domain_bpb": {"arxiv": 0.75, "code": 0.71, "wikipedia": 1.03},
        },
    ]
    results_file.write_text(
        "\n".join(json.dumps(r) for r in sample_rows) + "\n", encoding="utf-8"
    )
    eci_file.write_text(
        json.dumps(
            {
                "gemma-1-2b": {"eci": 76.0, "eci_ci_low": 73.0, "eci_ci_high": 79.0},
                "gemma-2-9b": {"eci": 108.5, "eci_ci_low": 105.5, "eci_ci_high": 111.5},
                "gemma-3-12b": {"eci": 121.5, "eci_ci_low": 118.5, "eci_ci_high": 124.5},
                "gemma-4-26b-a4b": {"eci": 141.5, "eci_ci_low": 138.0, "eci_ci_high": 145.0},
            }
        ),
        encoding="utf-8",
    )

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "plot_frontier.py"),
            "--results",
            str(results_file),
            "--eci",
            str(eci_file),
            "--out-dir",
            str(plots_dir),
        ],
        check=True,
    )

    assert (plots_dir / "1_openai_loss_trajectory.png").exists()
    assert (plots_dir / "2_scaling_pareto_frontier.png").exists()
    assert (plots_dir / "3_anthropic_eci_vs_loss.png").exists()
    assert (plots_dir / "4_domain_bpb_breakdown.png").exists()
