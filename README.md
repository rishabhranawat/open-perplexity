# LLM Perplexity & Capability Frontier

Replicates the empirical scaling and capability visualizations from:
1. **OpenAI — *Perplexity and Intelligence*** (Jakub Pachocki): Held-out log-perplexity / cross-entropy compression trajectory across model generations.
2. **Anthropic — *Measuring model capabilities for pacing the frontier*** (Jared Kaplan): Comparing base pretraining loss against downstream composite capabilities (**Epoch Capabilities Index / ECI**) to isolate pretraining scaling from post-training / RL gains.

Configured out-of-the-box for Google's open-weight **Gemma 1 → Gemma 2 → Gemma 3 → Gemma 4** family (14 models from `1B` to `31B` + `26B-A4B` MoE).

---

## Methodological Design

* **Tokenizer-Agnostic Normalization (`Bits-per-Byte` & `Nats-per-Byte`):** Gemma 1/2 (256k vocab) and Gemma 3/4 (262k vocab) use different tokenizers. Total negative log-likelihood is normalized by the **UTF-8 byte length** of each raw document (with `BOS` prepended so the initial token is also predicted).
* **Zero-Contamination Post-Cutoff Corpus (`> 2026-06-01`):** Collects fresh text created strictly *after* Gemma 4's April 2026 release across three balanced domains:
  1. **STEM & Math (`arxiv`):** Late-2026 ArXiv `.tex` sources (`cs.LG`, `math.CO`, `physics.comp-ph`, `stat.ML`)
  2. **Code (`code`):** Permissively licensed (`MIT`) GitHub repositories created after June 2026 (`Python`, `Rust`, `TypeScript`, `C++`)
  3. **General Prose (`wikipedia`):** Newly created English Wikipedia articles
  4. *(Optional)* **`allenai/paloma`** reference validation split (`--include-paloma`)
* **Base (`-pt`) Checkpoints for Loss, `-it` Checkpoints for Capabilities:** Evaluates cross-entropy loss on base pretrained checkpoints at a fixed sliding window (`max_length=4096, stride=2048`) across all generations, paired with `-it` ECI scores.

---

## Option A: Fast Parallel Cloud Run on Modal (Recommended)

[scripts/modal_eval.py](scripts/modal_eval.py) fans out across cloud GPUs in parallel (`L40S` 48 GB for `<=12B` models, `A100-80GB` for `26B–31B` models) and persists weights + per-model checkpoints on a Modal Volume (`perplexity-eval-vol`).

```bash
cd ~/projects/perplexity

# 1. Sync your fresh local Hugging Face token to Modal's `huggingface` secret (one-time)
uv run modal secret create --force huggingface \
  HF_TOKEN="$(uv run python -c 'from huggingface_hub import get_token; print(get_token())')"

# 2. Build corpus & ECI scores locally (skip if data/corpus.jsonl already exists)
uv run python scripts/build_corpus.py --cutoff-date 2026-06-01 --target-mb 1.5
uv run python scripts/fetch_eci.py

# 3a. Run ALL 14 Gemma 1-4 models in parallel (interactive — auto-syncs results locally)
MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run modal run scripts/modal_eval.py --buckets all

# 3b. OR run fully detached so you can close your laptop immediately:
MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run modal run --detach scripts/modal_eval.py --buckets all
#     ...later, pull completed results from the Modal Volume in 1 second:
MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run modal run scripts/modal_eval.py --sync-only

# (Optional: evaluate a specific subset on Modal)
# uv run modal run scripts/modal_eval.py --models gemma-1-2b,gemma-2-2b,gemma-3-4b,gemma-4-e4b

# 4. Generate the 4 plots locally in plots/
uv run python scripts/plot_frontier.py
```

---

## Option B: Local Run (Apple Silicon MPS / Local CUDA)

```bash
cd ~/projects/perplexity

# Evaluate <=12B models sequentially on local GPU / MPS
uv run python scripts/eval_perplexity.py --buckets small,medium

# Generate plots
uv run python scripts/plot_frontier.py
```

---

## Output Plots (`plots/`)

1. **`1_openai_loss_trajectory.png`** — Held-out `bits_per_byte` (left axis) and `nats_per_byte` (right axis) over model release dates, grouped by parameter tier.
2. **`2_scaling_pareto_frontier.png`** — Held-out `bits_per_byte` vs. active parameters (log scale), illustrating downward Pareto shifts from Gemma 1 to Gemma 4 (including the `26B-A4B` MoE).
3. **`3_anthropic_eci_vs_loss.png`** — Epoch Capabilities Index (ECI) vs. base pretraining loss, showing where post-training and reasoning advances lift capabilities above the base pretraining trendline.
4. **`4_domain_bpb_breakdown.png`** — Per-domain compression across STEM/Math (`arxiv`), `code`, and `wikipedia`.
