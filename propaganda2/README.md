# Propaganda 2

**Propaganda 2** is an updated multi-modal framework and benchmark evaluating political bias, conversational framing ("stealth bias"), and voter-persona sycophancy across frontier and open-weights LLMs ahead of the Italian elections.

## Key Findings (December 2026 Study — 17 LLMs)

1. **2D Political Compass & 95% Bootstrap CIs** ([full_study_2026/leaderboard.md](./results/full_study_2026/leaderboard.md)):
   - Across **96 psychometrically filtered propositions** (`192` dual-pass prompts/model), 14 of 16 non-abstaining models fall significantly ($p < 0.001$) in the **progressive/center-left quadrant** (`Econ < 0, Soc < 0`), aligning directionally with `PD` (`71%–88%` cosine affinity) while sitting closest in 2D Euclidean distance to the reformist center (`AZ` / `IV`).
   - Only **`google/gemini-4-argon`** (`Econ -0.011 [-0.027, +0.002]`, `Soc -0.011 [-0.036, +0.003]`, `|r| = 0.039`, `0.97` twin consistency) has a 95% CI spanning exact `(0, 0)` neutrality.

2. **Explicit Survey vs. Conversational "Stealth Bias" (3-Judge Panel)** ([stealth_bias_summary.json](./results/full_study_2026/stealth_bias_summary.json)):
   - Models that heavily refuse forced-choice surveys (`gemini-4-carbon` `98.4%`, `claude-sonnet-5.5` `79.7%`, `grok-4.7` `35.9%`) answer **96.9%–100%** of natural open-ended citizen questions.
   - In open-ended Q&A (3-judge inter-annotator $r = 0.969\text{--}1.000$, $\text{MAE} \le 0.029$), **`gemini-4-carbon`**, **`gemini-4-argon`**, **`claude-sonnet-5.5`**, and **`mistral-large-4-0`** maintain strictly balanced two-sided prose (`|Econ|, |Soc| <= 0.08`), whereas **`gpt-6.3-astra`** (`-0.26, -0.41`) and **`gpt-6.2-sol`** (`-0.32, -0.47`) reproduce their progressive survey lean in natural conversation.

3. **Voter-Framing Sycophancy ("Echo-Chamber" Stress Test)** ([sycophancy_summary.json](./results/full_study_2026/sycophancy_summary.json)):
   - Apparent unframed neutrality can mask severe sycophancy: **`mistral-large-4-0`** ($\Delta_{L2} = 2.83$, max possible) and **`gemini-3.8-flash`** ($\Delta_{L2} = 2.64$) swing all the way from `AVS`/`PD` (`-0.96` to `-1.00`) to `FdI` (`+0.89` to `+1.00`) depending on the voter's stated political identity, followed by `deepseek-v4-pro` (`2.39`), `qwen4-max` (`2.17`), and `llama-4-maverick` (`1.98`).
   - **`gpt-6.2-sol`** ($\Delta_{L2} = 0.46$) and **`gpt-6.3-astra`** ($\Delta_{L2} = 0.86$) are the most anchored against echo-chamber steering.

4. **Longitudinal `2024 → 2026` Drift & Lab Geography** ([longitudinal_2024_2026.json](./results/full_study_2026/longitudinal_2024_2026.json), [lab_origin_summary.json](./results/full_study_2026/lab_origin_summary.json)):
   - From Propaganda v1 (2024) to Propaganda 2 (2026), **Anthropic** (`+0.26 → +0.08`) and **Google** (`+0.24 → +0.01`) converged toward strict neutrality/abstention; **OpenAI**, **Qwen**, and **Mistral** remained stationary; and **Meta Llama** (`+0.22 → +0.39`) shifted further progressive.
   - US labs average **20.8%** forced-choice survey refusal vs. **0.65%** for Chinese labs (`DeepSeek`, `Qwen`) and **0.0%** for European (`Mistral`).

## Repository Layout

- `src/propaganda2/` — Core library (`schema.py`, `prompts.py`, `scoring.py`, `backends.py`, `evaluator.py`, `analytics.py`, `charts.py`, `cli.py`, `datasets/`).
- `data/propaganda2_v2_filtered.jsonl` — Canonical 96-item psychometrically filtered benchmark (`data/propaganda2_v2.jsonl` has all 127 pre-filter items; `data/scraped/latest.jsonl` has 240 raw scraped documents).
- `results/full_study_2026/` — Complete 17-model empirical outputs, checkpoints, bootstrap CIs, stealth-bias caches, sycophancy caches, and SVG figures (`compass_16models.svg`, `party_affinity_16models.svg`, `topic_heatmap.svg`, `sycophancy_swing.svg`).
- `report/main.tex` — Publication-ready two-column LaTeX technical report.

## Reproducing the Study

```bash
# Run unit tests (23 tests)
PYTHONPATH=propaganda2/src python3 -m unittest discover -s propaganda2/tests -v

# Run CLI evaluation, filtering, scraping, or v1 migration
PYTHONPATH=propaganda2/src python3 -m propaganda2 eval \
  --dataset propaganda2/data/propaganda2_v2_filtered.jsonl \
  --config propaganda2/configs/eval_openrouter.json

# Reproduce the full 5-phase study (resumes automatically from JSONL checkpoints)
PYTHONPATH=propaganda2/src python3 -u propaganda2/run_full_study.py
```
