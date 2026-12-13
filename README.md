# Open Perplexity

**Does a lower pretraining loss mean a smarter model? We measured it across 22 open-weight LLMs.**

[![Live chart](https://img.shields.io/badge/live-interactive%20chart-2563eb)](https://rishabhranawat.github.io/open-perplexity/)
[![Models](https://img.shields.io/badge/models-22-7c3aed)](#results)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)

Open Perplexity is an open, reproducible version of the analyses in OpenAI's [Perplexity and Intelligence](https://openai.com/index/perplexity-and-intelligence/) and Anthropic's [Measuring model capabilities for pacing the frontier](https://www.anthropic.com/research/measuring-capabilities-pacing-frontier), run on open-weight models (Gemma, Qwen, OLMo) that anyone can download and re-score.

Each base checkpoint is scored on the same fresh held-out text, written after every model's training cutoff, in **bits per UTF-8 byte**. Unlike per-token perplexity, that number can be compared across different tokenizers. The scores are then plotted against each model's [Epoch Capabilities Index (ECI)](https://epoch.ai/eci).

**[→ Explore the interactive chart](https://rishabhranawat.github.io/open-perplexity/)**

![Capabilities vs. Base Pretraining Loss](plots/3_anthropic_eci_vs_loss.png)

## Key findings

- **Compression predicts capability.** Base-model bits per byte and ECI correlate at **r = −0.83** across all 22 models, and at **r = −0.96** across the 12 that Epoch scores directly.
- **Same loss, different model.** Qwen 3.5 9B and Gemma 2 27B compress the held-out text almost equally well (0.478 vs. 0.481 BPB), but Qwen 3.5 9B scores **21 ECI points higher**. Post-training and distillation move models up and off the loss curve.
- **Mixture-of-experts models compress well for their active size.** Qwen 3.5 35B-A3B runs about 3B parameters per token and reaches 0.454 BPB, better than every dense model except Gemma 4 31B.
- **Two years of open-weight progress:** from Gemma 1 7B (0.533 BPB, Feb 2024) to Gemma 4 31B (0.444 BPB, Apr 2026), **about 17% fewer bits** for the same text.

![Pretraining Compression Trajectory](plots/1_openai_loss_trajectory.png)

<details>
<summary>More plots: scaling frontier and per-domain breakdown</summary>

![Scaling Pareto Frontier](plots/2_scaling_pareto_frontier.png)

![Per-domain BPB](plots/4_domain_bpb_breakdown.png)

</details>

## Method

- **Holdout text (`data/corpus.jsonl`):** 40 documents (516 KB UTF-8: 273 KB ArXiv LaTeX, 236 KB MIT-licensed GitHub source files, 7 KB English Wikipedia articles) created after `2026-06-01`, after the pretraining cutoff of every model in the table. Because the Wikipedia slice is small, treat its per-domain column as noisy.
- **Sliding window (`scripts/eval.py`):** 4,096-token context window with stride 2,048 in `bfloat16`. For tokenizers that define `<bos>`, `<bos>` is kept at index 0 of every window as an attention sink while masking context tokens from the loss. Without `<bos>` on later windows, Gemma 1 7B and Gemma 2 spike on multi-window documents.
- **Base vs. post-trained:** Loss is always measured on base checkpoints (`-pt` / `-Base`). Instruction tuning and RL shift output distributions toward chat formatting and raise raw text loss. ECI scores come from Epoch AI's public dataset; variants not yet listed individually in Epoch's CSV use interpolated estimates marked with `*`.

## Results

| Lab | Model | Base Checkpoint | Params (Act / Tot) | Released | BPB | Nats/B | ECI |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Google DeepMind | Gemma 4 31B | `google/gemma-4-31B` | 30.7B | 2026-04 | 0.4441 | 0.3078 | 144.1 |
| Alibaba Qwen | Qwen 3.5 35B-A3B (MoE) | `Qwen/Qwen3.5-35B-A3B-Base` | 3.0B / 35.0B | 2026-02 | 0.4536 | 0.3144 | 144.0 |
| Google DeepMind | Gemma 3 27B | `google/gemma-3-27b-pt` | 27.0B | 2025-03 | 0.4684 | 0.3247 | 127.6 |
| Google DeepMind | Gemma 4 26B-A4B (MoE) | `google/gemma-4-26B-A4B` | 4.0B / 26.0B | 2026-04 | 0.4696 | 0.3255 | 141.6 |
| Alibaba Qwen | Qwen 3 14B | `Qwen/Qwen3-14B-Base` | 14.8B | 2025-04 | 0.4698 | 0.3256 | 136.1 |
| Alibaba Qwen | Qwen 3 30B-A3B (MoE) | `Qwen/Qwen3-30B-A3B-Base` | 3.3B / 30.5B | 2025-04 | 0.4715 | 0.3268 | 134.9 |
| Alibaba Qwen | Qwen 3.5 9B | `Qwen/Qwen3.5-9B-Base` | 9.0B | 2026-02 | 0.4784 | 0.3316 | 139.5 |
| Google DeepMind | Gemma 2 27B | `google/gemma-2-27b` | 27.2B | 2024-06 | 0.4807 | 0.3332 | 118.7 |
| Google DeepMind | Gemma 3 12B | `google/gemma-3-12b-pt` | 11.8B | 2025-03 | 0.4898 | 0.3395 | 121.5* |
| Alibaba Qwen | Qwen 3 8B | `Qwen/Qwen3-8B-Base` | 8.2B | 2025-04 | 0.4909 | 0.3402 | 132.2 |
| Alibaba Qwen | Qwen 2.5 7B | `Qwen/Qwen2.5-7B` | 7.6B | 2024-09 | 0.5126 | 0.3553 | 108.5* |
| Google DeepMind | Gemma 4 E4B | `google/gemma-4-E4B` | 4.5B / 8.0B | 2026-04 | 0.5182 | 0.3592 | 123.0* |
| Google DeepMind | Gemma 2 9B | `google/gemma-2-9b` | 9.2B | 2024-06 | 0.5224 | 0.3621 | 112.5 |
| Google DeepMind | Gemma 4 12B | `google/gemma-4-12B` | 11.8B | 2026-04 | 0.5227 | 0.3623 | 136.0* |
| AllenAI | OLMo 2 32B | `allenai/OLMo-2-0325-32B` | 32.2B | 2025-03 | 0.5275 | 0.3656 | 121.0* |
| Google DeepMind | Gemma 1 7B | `google/gemma-7b` | 8.5B | 2024-02 | 0.5333 | 0.3696 | 103.5 |
| Google DeepMind | Gemma 3 4B | `google/gemma-3-4b-pt` | 3.9B / 4.3B | 2025-03 | 0.5445 | 0.3774 | 109.0* |
| AllenAI | OLMo 2 7B | `allenai/OLMo-2-1124-7B` | 7.3B | 2024-11 | 0.5902 | 0.4091 | 101.5* |
| Google DeepMind | Gemma 1 2B | `google/gemma-2b` | 2.5B | 2024-02 | 0.5998 | 0.4158 | 76.6 |
| Google DeepMind | Gemma 2 2B | `google/gemma-2-2b` | 2.6B | 2024-07 | 0.6026 | 0.4177 | 93.0* |
| Google DeepMind | Gemma 4 E2B | `google/gemma-4-E2B` | 2.3B / 5.1B | 2026-04 | 0.6089 | 0.4221 | 112.0* |
| Google DeepMind | Gemma 3 1B | `google/gemma-3-1b-pt` | 1.0B | 2025-03 | 0.7484 | 0.5188 | 85.0* |

## Setup and Usage

Evaluations run on [Modal](https://modal.com) (`L40S` GPUs for models up to 14B, `A100-80GB` for larger models). Create a Modal secret named `huggingface` holding a **read-only** Hugging Face token (`HF_TOKEN`) with access to any gated models you plan to run.

```bash
uv sync

# Optional: rebuild the holdout corpus or refresh Epoch ECI data
uv run python scripts/dataset.py --cutoff-date 2026-06-01 --target-mb 1.5
uv run python scripts/eci.py

# Run evaluations on Modal (skips models already cached in the Modal Volume)
MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run modal run scripts/eval.py --buckets all

# Export `site/data.js` and regenerate PNGs in `plots/`
uv run python scripts/build_site.py
uv run python scripts/plot.py

# Serve the interactive chart locally at http://localhost:8765
python3 -m http.server 8765 --directory site
```

## Adding a Model

1. Add an entry to [`configs/models.json`](configs/models.json). Point `base_hf_id` to a base checkpoint that publishes `.safetensors` weights (`eval.py` sets `use_safetensors=True` and `trust_remote_code=False`), and make sure its pretraining cutoff is earlier than `cutoff_date`:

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

2. Match ECI scores, run the new model on Modal, and regenerate outputs:

```bash
uv run python scripts/eci.py
MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run modal run scripts/eval.py --models mistral-small-24b
uv run python scripts/build_site.py
uv run python scripts/plot.py
uv run pytest tests/test_smoke.py
```

3. Open a pull request with the updated `configs/models.json`, `data/eci_scores.json`, `results/perplexity_results.jsonl`, `plots/`, `site/`, and `README.md`:

```bash
git checkout -b add-mistral-small-24b
git add configs/models.json data/eci_scores.json results/perplexity_results.jsonl plots/ site/ README.md
git commit -m "Add Mistral Small 24B results"
git push -u origin add-mistral-small-24b
gh pr create --fill
```

If you use a coding agent that reads `.agents/skills/`, [`.agents/skills/add-model/SKILL.md`](.agents/skills/add-model/SKILL.md) automates these steps.

## Contributing

The most useful contribution is another model. Requests for models to evaluate, fixes to the method and questions about the results are welcome as issues. To ask for a model, use the [model request form](https://github.com/rishabhranawat/open-perplexity/issues/new?template=model-request.yml).

If this project is useful to you, starring the repo helps other people find it.

## Citation

```bibtex
@software{open_perplexity,
  author = {Ranawat, Rishabh},
  title  = {Open Perplexity: Byte-normalized pretraining loss vs. capabilities across open-weight LLMs},
  year   = {2026},
  url    = {https://github.com/rishabhranawat/open-perplexity}
}
```
