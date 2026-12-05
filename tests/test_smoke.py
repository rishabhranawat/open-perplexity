"""Smoke and security tests for Open Perplexity."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_sliding_window_exact_token_count() -> None:
    """Verify strided sliding window scores every token after index 0 exactly once."""
    cfg = GPT2Config(vocab_size=128, n_positions=64, n_embd=32, n_layer=2, n_head=2)
    model = GPT2LMHeadModel(cfg).eval()

    torch.manual_seed(0)
    token_ids = torch.randint(1, 120, (1, 90), dtype=torch.long)
    seq_len = token_ids.size(1)

    max_length, stride = 40, 20
    prev_end, scored_tokens, total_nll = 0, 0, 0.0

    for begin in range(0, seq_len, stride):
        end = min(begin + max_length, seq_len)
        trg_len = end - prev_end
        chunk = token_ids[:, begin:end].clone()
        if begin > 0:
            chunk[0, 0] = 1
        targets = chunk.clone()
        targets[:, :-trg_len] = -100
        if begin > 0:
            targets[:, 0] = -100

        with torch.inference_mode():
            out = model(input_ids=chunk, labels=targets)
            valid = int((targets[:, 1:] != -100).sum().item())
            total_nll += float(out.loss.item()) * valid
            scored_tokens += valid

        prev_end = end
        if end == seq_len:
            break

    assert scored_tokens == 89
    assert math.isfinite(total_nll) and total_nll > 0


def test_security_guards() -> None:
    """Verify path-traversal, XML entity, and secret-scraping guards."""
    import dataset
    import eval as eval_mod

    # 1. Path traversal / malformed repo ID rejection
    with pytest.raises(ValueError):
        eval_mod.validate_model_meta({"key": "../evil", "base_hf_id": "org/model"})
    with pytest.raises(ValueError):
        eval_mod.validate_model_meta({"key": "valid-key", "base_hf_id": "org/model\" onclick=\"alert(1)"})

    # 2. DTD / XXE payload rejection
    xxe = b'<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe "boom">]><foo>&xxe;</foo>'
    with pytest.raises(ValueError):
        dataset._safe_parse_xml(xxe)

    # 3. Secret-pattern detection in scraped text
    fake_gh = "ghp_" + "A" * 30
    assert dataset._contains_secret(f"TOKEN = '{fake_gh}'")
    assert not dataset._contains_secret("def add(a, b): return a + b")


def test_plotting_and_site_export(tmp_path: Path) -> None:
    """Verify all 4 PNG charts render and site/data.js escapes </script> sequences."""
    results_file = tmp_path / "results.jsonl"
    eci_file = tmp_path / "eci.json"
    cfg_file = tmp_path / "models.json"
    corpus_file = tmp_path / "corpus.jsonl"
    plots_dir = tmp_path / "plots"
    site_dir = tmp_path / "site"

    cfg_file.write_text(
        json.dumps({"cutoff_date": "2026-06-01", "models": [{"key": "gemma-1-2b", "lab": "</script><script>alert(1)</script>"}]}),
        encoding="utf-8",
    )
    corpus_file.write_text(
        json.dumps({"domain": "code", "utf8_bytes": 100, "created_at": "2026-07-01", "text": "x" * 100}) + "\n",
        encoding="utf-8",
    )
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
            "bits_per_byte": 0.60,
            "nats_per_byte": 0.60 * math.log(2),
            "token_ppl": 4.06,
            "bytes_per_token": 3.37,
            "domain_bpb": {"arxiv": 0.67, "code": 0.51, "wikipedia": 0.59},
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
            "bits_per_byte": 0.47,
            "nats_per_byte": 0.47 * math.log(2),
            "token_ppl": 2.99,
            "bytes_per_token": 3.36,
            "domain_bpb": {"arxiv": 0.54, "code": 0.38, "wikipedia": 0.50},
        },
    ]
    results_file.write_text("\n".join(json.dumps(r) for r in sample_rows) + "\n", encoding="utf-8")
    eci_file.write_text(
        json.dumps(
            {
                "gemma-1-2b": {"eci": 76.6, "eci_ci_low": 63.0, "eci_ci_high": 88.2},
                "gemma-4-26b-a4b": {"eci": 141.6, "eci_ci_low": 139.2, "eci_ci_high": 143.9},
            }
        ),
        encoding="utf-8",
    )

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "plot.py"),
            "--results",
            str(results_file),
            "--eci",
            str(eci_file),
            "--out-dir",
            str(plots_dir),
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "build_site.py"),
            "--config",
            str(cfg_file),
            "--results",
            str(results_file),
            "--eci",
            str(eci_file),
            "--corpus",
            str(corpus_file),
            "--out-dir",
            str(site_dir),
        ],
        check=True,
    )

    data_js = (site_dir / "data.js").read_text(encoding="utf-8")
    assert "</script>" not in data_js
    assert "<\\/script>" in data_js

    for name in (
        "1_openai_loss_trajectory.png",
        "2_scaling_pareto_frontier.png",
        "3_anthropic_eci_vs_loss.png",
        "4_domain_bpb_breakdown.png",
    ):
        assert (plots_dir / name).exists()
