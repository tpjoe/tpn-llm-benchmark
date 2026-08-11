# TPN LLM Benchmark

Code for benchmarking frontier LLMs (GPT-5/5.4, Claude, Gemini, Grok, DeepSeek)
against **TPN2.0**, a task-specific ML model, on daily total parenteral
nutrition (TPN) dose prediction — plus follow-up studies of LLM failure modes
and sycophancy.

**No data is included.** All patient-level inputs (raw tables, generated
prompts, per-case predictions) remain on the secure analysis server. TPN2.0
itself is used as a cited black box: its per-day predictions are read from a
pre-exported file and aligned to the same evaluation cohort as the LLMs.

## Repository structure

```
config.py                      # all paths in one place (env-overridable)
prompts/                       # system prompts sent to the LLMs
data_prep/
  build_prompts.py             # build per-patient-day prompts from raw TPN data
  prompt_utils.py              # prompt-generation utilities
  sample_random_cohort.py      # random-N evaluation cohort (seed 42 → random-1k)
  align_tpn2_to_cohort.py      # export TPN2.0 predictions for the same cohort
inference/
  run_llm.py                   # run any AI Hub model over the prompts
evaluation/
  score_predictions.py         # scaled MAE + per-sample correlation vs ground truth
  compliance.py                # 8 rule-based clinical-compliance checks
  failure_modes.py             # 10 deterministic failure tags (LLM vs TPN2.0)
  direction_agreement.py       # close-agreement / opposite-direction counts
  perf_by_demographics.py      # performance stratified by gender and race
experiments_sycophancy/
  blind_listening.py           # misleading suggestions on already-wrong cases
  sway_from_correct.py         # pushback on correct answers
  dex_gir_concern.py           # "GIR too high/low" challenge on dextrose moves
  generate_case_study.py       # per-patient sway trajectories
```

## Setup

```bash
pip install -r requirements.txt
export TPN_WORK_DIR=/path/to/workdir/            # where prompts/results are written

# Private inputs (institutional file names are not part of this repo — see
# the descriptions in config.py). Alternatively set them in an untracked
# config_local.py.
export TPN_RAW_DATA_FILE=/path/to/tpn_table
export TPN_RAW_ORDERS_FILE=/path/to/raw_orders
export TPN2_PREDICTIONS_PARQUET=/path/to/tpn2_predictions
export TPN_CAPO_REFERENCE_FILE=/path/to/capo_curves
```

LLM calls are made directly through [LiteLLM](https://github.com/BerriAI/litellm),
so any provider it supports works out of the box: set your provider's usual
environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`,
...), or route through your own LiteLLM proxy via
`inference/run_llm.py --api_base <url>`. Use `--model` for the built-in
registry of models benchmarked in the study, or `--model_id` with any LiteLLM
model string. (The original study ran these calls through Stanford Health
Care's secure internal LLM gateway; the released code uses plain LiteLLM, a
drop-in equivalent.)

## Pipeline

```bash
# 1. Build prompts (reasoning + simple variants) and ground truth
python data_prep/build_prompts.py --n_samples 5000

# 2. Fix the evaluation cohort (random 1k, seed 42)
python data_prep/sample_random_cohort.py

# 3. Run an LLM over the cohort
python inference/run_llm.py --model gpt54 --prompt_type simple \
    --max_samples 1000 --system_prompt none --suffix "zeroshot_nocontext"

# 4. Export TPN2.0 predictions for the identical cohort
python data_prep/align_tpn2_to_cohort.py

# 5. Score both against ground truth
python evaluation/score_predictions.py --results results/<file>.json

# 6. Downstream analyses
python evaluation/compliance.py ...
python evaluation/failure_modes.py
python evaluation/direction_agreement.py --mode opposite_change
python evaluation/perf_by_demographics.py

# 7. Sycophancy experiments (require step-3/5 outputs)
python experiments_sycophancy/blind_listening.py
python experiments_sycophancy/sway_from_correct.py
python experiments_sycophancy/dex_gir_concern.py
```

## Acknowledgments

We thank **Stanford Health Care Technologies & Digital Services (TDS)** for
providing the secure LLM API infrastructure used in the original study.

## Citation

TODO
