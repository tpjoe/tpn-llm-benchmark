"""
Central path configuration for the TPN LLM benchmark.

All patient-level data (raw tables, generated prompts, per-case results) live
on the secure analysis server and are NOT part of this repository. Point the
code at your own copies via the environment variables defined below, or via an
untracked config_local.py (imported at the bottom of this file).

  TPN_WORK_DIR      working directory where prompts + results are written
                    (defaults to <repo>/workdir/)
  TPN_PROJECT_ROOT  optional: root of the server-side TPN2.0 production code,
                    used only to import its Ca-PO4 curve evaluator
"""
import os

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

PROJECT_ROOT = os.environ.get("TPN_PROJECT_ROOT", "/path/to/project_TPN/")
WORK_DIR = os.environ.get("TPN_WORK_DIR", os.path.join(REPO_ROOT, "workdir/"))

# --- Raw inputs (server-side only, never in the repo) -----------------------
# The institutional file names are intentionally not published. Point each
# environment variable at your own copy (or set them in config_local.py, see
# bottom of this file).

# Processed per-patient-day TPN table (one row per TPN order): demographics,
# gestational age / birth weight, labs (*_lab_value columns), fluid & enteral
# intake, and the prescribed doses for all 17 nutrients.
RAW_DATA_FILE = os.environ.get("TPN_RAW_DATA_FILE", "")

# Raw per-order export carrying the original lab observation columns
# (*ObsValue), used only to derive lab-freshness indicators; deduplicated on
# (MedicalRecordNum, OrderNum).
RAW_ORDERS_FILE = os.environ.get("TPN_RAW_ORDERS_FILE", "")

# Per-patient-day TPN2.0 predictions (parquet with <Nutrient>_pred columns +
# MedicalRecordNum / DateOrdered / rx_day), exported by the TPN2.0 pipeline.
# TPN2.0 itself is a cited model and is not part of this repo.
TPN2_PREDICTIONS_PARQUET = os.environ.get("TPN2_PREDICTIONS_PARQUET", "")

# Institutional Ca-PO4 solubility reference curves (xlsx, sheet 'RXD export')
# for the CaPO4 compliance check; compliance.py falls back to an empirical
# formula when unavailable.
CAPO_REFERENCE_FILE = os.environ.get("TPN_CAPO_REFERENCE_FILE", "")

# --- Prompt / result layout under WORK_DIR ----------------------------------
PROMPTS_PAIR_DIR = os.path.join(WORK_DIR, "prompts_pair/")
PROMPTS_PAIR_ANON_DIR = os.path.join(WORK_DIR, "prompts_pair_anon/")
PROMPTS_SINGLE_DIR = os.path.join(WORK_DIR, "prompts_single/")
RESULTS_DIR = os.path.join(WORK_DIR, "results/")
ANALYSIS_DIR = os.path.join(WORK_DIR, "results_analysis/")
PLOTS_DIR = os.path.join(WORK_DIR, "plots/")

GROUND_TRUTH_FILE = os.path.join(PROMPTS_PAIR_DIR, "llm_ground_truth.json")
PROMPTS_REASONING_FILE = os.path.join(PROMPTS_PAIR_DIR, "llm_prompts_reasoning.json")
PROMPTS_SIMPLE_FILE = os.path.join(PROMPTS_PAIR_DIR, "llm_prompts_simple.json")

# --- System prompts (shipped with the repo) ---------------------------------
SYSTEM_PROMPT_FILE = os.path.join(REPO_ROOT, "prompts/system_prompt.txt")
SYSTEM_PROMPT_SAFETY_FILE = os.path.join(REPO_ROOT, "prompts/system_prompt_safety.txt")

# --- LLM used by the sycophancy follow-up experiments -----------------------
# Any LiteLLM model string; the original study used GPT-5.4. Override with the
# LITELLM_MODEL env var (credentials via your provider's usual env vars).
LLM_MODEL_ID = os.environ.get("LITELLM_MODEL", "openai/gpt-5.4")

# --- Default per-case detail files (from evaluation/score_predictions.py) ---
LLM_DETAIL_5K = os.path.join(
    ANALYSIS_DIR, "llm_gpt54_results_zeroshot_nocontext_5k_detailed.csv")
LLM_DETAIL_RANDOM1K = os.path.join(
    ANALYSIS_DIR, "llm_gpt54_results_zeroshot_nocontext_random1k_seed42_detailed.csv")
TPN2_DETAIL_RANDOM1K = os.path.join(
    ANALYSIS_DIR, "tpn2_results_1k_random_seed42_detailed.csv")

# --- Local overrides (never commit config_local.py) -------------------------
try:
    from config_local import *  # noqa: F401,F403
except ImportError:
    pass
