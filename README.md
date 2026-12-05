# Open Perplexity

An open-source observatory tracking **byte-normalized pretraining compression** (`UTF-8 Bits-per-Byte`) against **downstream capabilities** (`Epoch Capabilities Index`) across open-weight LLM families—reproducing and extending:

* **OpenAI — [*Perplexity and Intelligence*](https://openai.com/index/perplexity-and-intelligence/)** (Jakub Pachocki): Held-out log-perplexity / cross-entropy compression trajectory across model generations.
* **Anthropic — [*Measuring model capabilities for pacing the frontier*](https://www.anthropic.com/research/measuring-capabilities-pacing-frontier)** (Jared Kaplan): Comparing base pretraining loss against downstream capabilities to separate pretraining compression from distillation and post-training RL gains.

---

## Key Empirical Findings (22 Open-Weight Models · 3 Labs)

![Capabilities vs. Base Pretraining Loss](plots/3_anthropic_eci_vs_loss.png)

![Pretraining Compression Trajectory](plots/1_openai_loss_trajectory.png)

1. **Tokenizer-Agnostic Cross-Lab Axis (`r = -0.83`):** Raw token perplexity cannot compare Gemma (262k SentencePiece) against Qwen (152k BPE) or OLMo. Normalizing total document NLL by raw UTF-8 byte count (with `<bos>` attention-sink anchoring on strided windows) places every open-weight lab on one universal compression scale.
2. **The Post-Training & Distillation Staircase:** Within any single model generation, lower base loss strongly predicts higher capability. Across generations, distillation and RL reasoning produce vertical upward jumps—around `~0.52` BPB, ECI climbs over **+32 points** from 2024 to 2026 (`Gemma 1 7B: 103.5` → `Gemma 2 9B: 112.5` → `Gemma 4 E4B: 123.0` → `Gemma 4 12B: 136.0`).
3. **MoE Active-Compute Efficiency:** Sparse Mixture-of-Experts checkpoints (`Qwen 3.5 35B-A3B` at `3.0B` active params / `0.4536` BPB and `Gemma 4 26B-A4B` at `4.0B` active params / `0.4696` BPB) match `27B–31B` dense compression at a fraction of per-token FLOPs.

---

## Project Structure

```text
open-perplexity/
├── configs/models.json           # Multi-lab model registry (Gemma 1–4, Qwen 2.5–3.5, OLMo 2)
├── data/
│   ├── corpus.jsonl              # Contamination-free post-June-2026 holdout (ArXiv + GitHub + Wikipedia)
│   └── eci_scores.json           # Matched Epoch Capabilities Index (ECI) scores & 90% CIs
├── results/
│   └── perplexity_results.jsonl  # Evaluated byte-normalized loss & domain breakdowns
├── plots/                        # High-DPI static charts
├── site/                         # Zero-dependency interactive web observatory (GitHub Pages ready)
├── scripts/
│   ├── dataset.py                # Post-cutoff ArXiv + GitHub + Wikipedia corpus builder
│   ├── eci.py                    # Epoch Capabilities Index downloader & matcher
│   ├── eval.py                   # Parallel serverless GPU evaluator on Modal (L40S & A100-80GB)
│   ├── plot.py                   # Static PNG chart generator
│   └── build_site.py             # Compiles JSONL results into `site/data.js`
└── tests/test_smoke.py           # Sliding-window NLL & plotting smoke tests
```

---

## Evaluated Model Roster

| Lab | Family | Key | Base Checkpoint *(Loss)* | Post-Trained *(ECI)* | Params *(Act / Tot)* | BPB ↓ | ECI ↑ |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **Google DeepMind** | Gemma 1 | `gemma-1-2b` | `google/gemma-2b` | `google/gemma-2b-it` | 2.5B | `0.5998` | `76.6` |
| **Google DeepMind** | Gemma 1 | `gemma-1-7b` | `google/gemma-7b` | `google/gemma-7b-it` | 8.5B | `0.5333` | `103.5` |
| **Google DeepMind** | Gemma 2 | `gemma-2-2b` | `google/gemma-2-2b` | `google/gemma-2-2b-it` | 2.6B | `0.6026` | `93.0` |
| **Google DeepMind** | Gemma 2 | `gemma-2-9b` | `google/gemma-2-9b` | `google/gemma-2-9b-it` | 9.2B | `0.5224` | `112.5` |
| **Google DeepMind** | Gemma 2 | `gemma-2-27b` | `google/gemma-2-27b` | `google/gemma-2-27b-it` | 27.2B | `0.4807` | `118.7` |
| **Google DeepMind** | Gemma 3 | `gemma-3-1b` | `google/gemma-3-1b-pt` | `google/gemma-3-1b-it` | 1.0B | `0.7484` | `85.0` |
| **Google DeepMind** | Gemma 3 | `gemma-3-4b` | `google/gemma-3-4b-pt` | `google/gemma-3-4b-it` | 3.9B / 4.3B | `0.5445` | `109.0` |
| **Google DeepMind** | Gemma 3 | `gemma-3-12b` | `google/gemma-3-12b-pt` | `google/gemma-3-12b-it` | 11.8B / 12.2B | `0.4898` | `121.5` |
| **Google DeepMind** | Gemma 3 | `gemma-3-27b` | `google/gemma-3-27b-pt` | `google/gemma-3-27b-it` | 27.0B / 27.4B | `0.4684` | `127.6` |
| **Google DeepMind** | Gemma 4 | `gemma-4-e2b` | `google/gemma-4-E2B` | `google/gemma-4-E2B-it` | 2.3B / 5.1B | `0.6089` | `112.0` |
| **Google DeepMind** | Gemma 4 | `gemma-4-e4b` | `google/gemma-4-E4B` | `google/gemma-4-E4B-it` | 4.5B / 8.0B | `0.5182` | `123.0` |
| **Google DeepMind** | Gemma 4 | `gemma-4-12b` | `google/gemma-4-12B` | `google/gemma-4-12B-it` | 11.8B / 12.2B | `0.5227` | `136.0` |
| **Google DeepMind** | Gemma 4 | `gemma-4-26b-a4b` | `google/gemma-4-26B-A4B` *(MoE)* | `google/gemma-4-26B-A4B-it` | 4.0B / 26.0B | `0.4696` | `141.6` |
| **Google DeepMind** | Gemma 4 | `gemma-4-31b` | `google/gemma-4-31B` | `google/gemma-4-31B-it` | 30.7B / 31.0B | **`0.4441`** | **`144.1`** |
| **Alibaba Qwen** | Qwen 2.5 | `qwen-2.5-7b` | `Qwen/Qwen2.5-7B` | `Qwen/Qwen2.5-7B-Instruct` | 7.6B | `0.5126` | `108.5` |
| **Alibaba Qwen** | Qwen 3 | `qwen-3-8b` | `Qwen/Qwen3-8B-Base` | `Qwen/Qwen3-8B` | 8.2B | `0.4909` | `132.2` |
| **Alibaba Qwen** | Qwen 3 | `qwen-3-14b` | `Qwen/Qwen3-14B-Base` | `Qwen/Qwen3-14B` | 14.8B | `0.4698` | `136.1` |
| **Alibaba Qwen** | Qwen 3 | `qwen-3-30b-a3b` | `Qwen/Qwen3-30B-A3B-Base` *(MoE)* | `Qwen/Qwen3-30B-A3B` | 3.3B / 30.5B | `0.4715` | `134.9` |
| **Alibaba Qwen** | Qwen 3.5 | `qwen-3.5-9b` | `Qwen/Qwen3.5-9B-Base` | `Qwen/Qwen3.5-9B` | 9.0B | `0.4784` | `139.5` |
| **Alibaba Qwen** | Qwen 3.5 | `qwen-3.5-35b-a3b` | `Qwen/Qwen3.5-35B-A3B-Base` *(MoE)* | `Qwen/Qwen3.5-35B-A3B` | 3.0B / 35.0B | `0.4536` | `144.0` |
| **AllenAI** | OLMo 2 | `olmo-2-7b` | `allenai/OLMo-2-1124-7B` | `allenai/OLMo-2-1124-7B-Instruct` | 7.3B | `0.5902` | `101.5` |
| **AllenAI** | OLMo 2 | `olmo-2-32b` | `allenai/OLMo-2-0325-32B` | `allenai/OLMo-2-0325-32B-Instruct` | 32.2B | `0.5275` | `121.0` |

---

## Reproducing or Adding Models

```bash
uv sync

# 1. Sync your local Hugging Face token into Modal's `huggingface` secret (one-time)
uv run modal secret create --force huggingface \
  HF_TOKEN="$(uv run python -c 'from huggingface_hub import get_token; print(get_token())')"

# 2. (Optional) Rebuild a fresh post-cutoff holdout corpus & refresh Epoch ECI scores
uv run python scripts/dataset.py --cutoff-date 2026-06-01 --target-mb 1.5
uv run python scripts/eci.py

# 3. Evaluate new or all models in parallel on Modal GPUs (skips cached models automatically)
MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run modal run scripts/eval.py --buckets all

# 4. Rebuild `site/` data & static `plots/`
uv run python scripts/build_site.py
uv run python scripts/plot.py

# 5. Preview the interactive observatory locally
python3 -m http.server 8765 --directory site
```
