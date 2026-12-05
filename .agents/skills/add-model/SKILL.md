---
name: add-model
description: >-
  Add one or more open-weight LLM checkpoints to Open Perplexity, evaluate their
  UTF-8 byte-normalized pretraining loss on the post-cutoff holdout corpus, match
  Epoch Capabilities Index (ECI) scores, rebuild the plots and static site, and
  open a pull request. Activate when the user asks to add, benchmark, or submit
  a new model or model family to open-perplexity.
---

# Adding a Model to Open Perplexity

Follow this checklist whenever adding new open-weight models to the repository.

## 1. Validate Checkpoints Before Editing

1. Confirm that a **base pretrained** Hugging Face checkpoint exists (never measure raw corpus perplexity on an instruction-tuned / RLHF checkpoint, as post-training shifts token entropy).
2. Confirm the model's pretraining cutoff / release date is **strictly earlier** than `cutoff_date` in [configs/models.json](../../../configs/models.json) (`2026-06-01` for the current holdout). If evaluating a newer model released after the holdout date, build a newer post-cutoff holdout snapshot first with `scripts/dataset.py`.
3. Verify Hugging Face download access (`HfApi().auth_check(base_hf_id)`), confirm the repository publishes `.safetensors` weights (`eval.py` enforces `use_safetensors=True` and `trust_remote_code=False`), and optionally pin `"revision"` to a specific commit SHA in `configs/models.json`. Use a **read-only** fine-grained `HF_TOKEN` inside Modal's `huggingface` secret.

## 2. Register the Model in `configs/models.json`

Append an entry to the `"models"` array in [configs/models.json](../../../configs/models.json):

```json
{
  "key": "mistral-small-24b",
  "lab": "Mistral AI",
  "family": "Mistral Small 3",
  "generation": 3,
  "size_label": "24B",
  "size_bucket": "large",
  "total_params_b": 23.6,
  "active_params_b": 23.6,
  "is_moe": false,
  "release_date": "2025-01-30",
  "base_hf_id": "mistralai/Mistral-Small-24B-Base-2501",
  "it_hf_id": "mistralai/Mistral-Small-24B-Instruct-2501",
  "native_ctx": 32768,
  "eci_aliases": ["Mistral Small 3", "Mistral-Small-24B-Instruct-2501"]
}
```

Field rules:
- `size_bucket`: `"small"` (`<=4.5B`), `"medium"` (`<=14B`, routed to `L40S` 48 GB), or `"large"` (`>14B`, routed to `A100-80GB`).
- `is_moe`: Set `true` for Mixture-of-Experts models and set `active_params_b` to per-token active parameters (distinct from `total_params_b`).
- If `family` is new, add a distinct hex color for it in `FAMILY_PALETTE` ([scripts/plot.py](../../../scripts/plot.py)) and `FAMILY_COLORS` ([site/index.html](../../../site/index.html)).

## 3. Match ECI Score & Run Perplexity Evaluation

```bash
# 1. Match Epoch Capabilities Index (or add a documented estimate in scripts/eci.py if absent)
uv run python scripts/eci.py

# 2. Evaluate ONLY the newly added model(s) on Modal (preserves cached checkpoints)
MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run modal run scripts/eval.py --models <new-model-key>
```

**Sanity check `results/perplexity_results.jsonl`:**
- Verify `total_utf8_bytes` matches existing rows (`528629` bytes for the 40-doc `2026-06-01` holdout).
- Verify `bits_per_byte` across `arxiv`, `code`, and `wikipedia` is in a sensible range (`~0.35–0.85` BPB) with no attention-sink spikes.

## 4. Rebuild Site, Plots, README Table & Run Tests

```bash
uv run python scripts/build_site.py
uv run python scripts/plot.py
uv run pytest tests/test_smoke.py -q
```

Update the Evaluated Model Roster table in [README.md](../../../README.md) with the new model's `BPB` and `ECI`.

## 5. Create a Branch and Pull Request

```bash
git checkout -b add-<new-model-key>
git add configs/models.json data/eci_scores.json results/perplexity_results.jsonl \
        plots/ site/ scripts/ README.md
git commit -m "Add <Model Name> evaluation results and update frontier plots"
git push -u origin add-<new-model-key>
gh pr create --fill
```
