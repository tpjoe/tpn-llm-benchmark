"""
Run LLM inference for TPN prediction evaluation via LiteLLM.
Works with any LiteLLM-compatible provider (OpenAI, Anthropic, Google, xAI,
DeepSeek, or your own LiteLLM proxy). Configure credentials through the
standard provider environment variables (OPENAI_API_KEY, ANTHROPIC_API_KEY,
GEMINI_API_KEY, ...) or point --api_base at a LiteLLM proxy.

The original study routed these calls through Stanford Health Care's internal
LLM gateway; that private routing package has been replaced here with direct
LiteLLM calls, a drop-in equivalent.
"""

import os
import json
import re
import argparse
from tqdm import tqdm
import litellm

# Path setup
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
PROMPTS_DIR = config.PROMPTS_PAIR_DIR
PROMPTS_FILE = config.PROMPTS_REASONING_FILE  # default
SYSTEM_PROMPT_FILE = config.SYSTEM_PROMPT_FILE
OUTPUT_DIR = config.RESULTS_DIR

# Model configurations - maps friendly name to a standard LiteLLM model id.
# Adjust ids to whatever your provider/proxy exposes, or bypass this registry
# entirely with --model_id.
MODELS = {
    # OpenAI GPT-5 family (reasoning models)
    "gpt5": {"litellm_id": "openai/gpt-5", "reasoning": True},
    "gpt5-mini": {"litellm_id": "openai/gpt-5-mini", "reasoning": True},
    "gpt5-nano": {"litellm_id": "openai/gpt-5-nano", "reasoning": True},

    # OpenAI GPT-5.4 family (newest)
    "gpt54": {"litellm_id": "openai/gpt-5.4", "reasoning": False},
    "gpt54-mini": {"litellm_id": "openai/gpt-5.4-mini", "reasoning": False},
    "gpt54-nano": {"litellm_id": "openai/gpt-5.4-nano", "reasoning": False},

    # OpenAI GPT-4.1
    "gpt41-nano": {"litellm_id": "openai/gpt-4.1-nano", "reasoning": False},

    # OpenAI o-series reasoning
    "o4-mini": {"litellm_id": "openai/o4-mini", "reasoning": True},

    # Anthropic Claude
    "claude-haiku-45": {"litellm_id": "anthropic/claude-haiku-4-5", "reasoning": False},
    "claude-sonnet-45": {"litellm_id": "anthropic/claude-sonnet-4-5", "reasoning": False},
    "claude-sonnet-46": {"litellm_id": "anthropic/claude-sonnet-4-6", "reasoning": False},
    "claude-opus-41": {"litellm_id": "anthropic/claude-opus-4-1", "reasoning": False},
    "claude-opus-46": {"litellm_id": "anthropic/claude-opus-4-6", "reasoning": False, "no_temperature": True},
    "claude-opus-47": {"litellm_id": "anthropic/claude-opus-4-7", "reasoning": False, "no_temperature": True},

    # xAI Grok
    "grok-3": {"litellm_id": "xai/grok-3", "reasoning": False},
    "grok-3-mini": {"litellm_id": "xai/grok-3-mini", "reasoning": False},

    # Google Gemini
    "gemini-25-pro": {"litellm_id": "gemini/gemini-2.5-pro", "reasoning": False},
    "gemini-25-flash": {"litellm_id": "gemini/gemini-2.5-flash", "reasoning": False},
    "gemini-25-flash-lite": {"litellm_id": "gemini/gemini-2.5-flash-lite", "reasoning": False},
    "gemini-20-flash-lite": {"litellm_id": "gemini/gemini-2.0-flash-lite", "reasoning": False},

    # DeepSeek
    "deepseek-r1": {"litellm_id": "deepseek/deepseek-reasoner", "reasoning": False},
}

MAX_COMPLETION_TOKENS = 10000


def load_prompts(prompts_file=PROMPTS_FILE):
    """Load prompts from JSON file."""
    with open(prompts_file, 'r') as f:
        return json.load(f)


def load_system_prompt(system_prompt_file=SYSTEM_PROMPT_FILE):
    """Load system prompt from text file. Returns None if file doesn't exist."""
    if os.path.exists(system_prompt_file):
        with open(system_prompt_file, 'r') as f:
            return f.read().strip()
    return None


def parse_json_response(response_text):
    """Extract JSON from model response. Returns (parsed_json, final_answer_text)."""
    # First try to find "FINAL ANSWER:" section
    final_answer_text = None
    final_match = re.search(r'FINAL ANSWER:\s*(.*)', response_text, re.DOTALL | re.IGNORECASE)
    if final_match:
        final_answer_text = final_match.group(1).strip()
        search_text = final_answer_text
    else:
        search_text = response_text

    # Try to find JSON block in markdown code fence
    json_match = re.search(r'```json\s*(.*?)\s*```', search_text, re.DOTALL)
    if json_match:
        json_str = json_match.group(1)
    else:
        # Try to find raw JSON object with FatDose
        json_match = re.search(r'\{[^{}]*"FatDose"[^{}]*\}', search_text, re.DOTALL)
        if json_match:
            json_str = json_match.group(0)
        else:
            return None, final_answer_text

    try:
        return json.loads(json_str), final_answer_text
    except json.JSONDecodeError:
        return None, final_answer_text


def run_single_inference(model_name, prompt, system_prompt=None, temperature=0.7,
                         api_base=None):
    """Run inference on a single prompt via LiteLLM."""
    config = MODELS[model_name]
    litellm_id = config["litellm_id"]
    is_reasoning = config["reasoning"]

    # For reasoning models (GPT-5 family): prepend context to user prompt
    # For other models: use system role
    if is_reasoning and system_prompt:
        combined_prompt = f"REFERENCE GUIDELINES:\n{system_prompt}\n\n---\n\n{prompt}"
        messages = [{"role": "user", "content": combined_prompt}]
    else:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

    # Build request kwargs
    request_kwargs = {
        "model": litellm_id,
        "messages": messages,
        "max_completion_tokens": MAX_COMPLETION_TOKENS,
    }
    if api_base:
        request_kwargs["api_base"] = api_base

    # Reasoning models need reasoning_effort to avoid context overflow
    if is_reasoning:
        request_kwargs["reasoning_effort"] = "low"
    elif not config.get("no_temperature", False):
        # Non-reasoning models that support temperature
        if temperature > 0:
            request_kwargs["temperature"] = temperature

    response = litellm.completion(**request_kwargs)
    return response.choices[0].message.content


def run_inference(model_name, prompts, max_samples=None, temperature=0.7,
                  output_dir=OUTPUT_DIR, system_prompt_file=SYSTEM_PROMPT_FILE,
                  output_suffix="", resume=True, api_base=None):
    """Run inference on all prompts. Saves after each sample."""

    config = MODELS[model_name]
    print(f"Model: {model_name} (LiteLLM id: {config['litellm_id']})")

    # Load system prompt
    system_prompt = load_system_prompt(system_prompt_file)
    if system_prompt:
        print(f"Loaded system prompt ({len(system_prompt)} chars)")
    else:
        print("No system prompt file found, running without system context")

    # Prepare output file
    os.makedirs(output_dir, exist_ok=True)
    suffix = f"_{output_suffix}" if output_suffix else ""
    output_file = os.path.join(output_dir, f"llm_{model_name}_results{suffix}.json")

    # Load existing results if resuming
    results = []
    completed_indices = set()
    failed_indices = set()

    if resume and os.path.exists(output_file):
        try:
            with open(output_file, 'r') as f:
                results = json.load(f)
                for r in results:
                    idx = r["index"]
                    if r.get("success", False):
                        completed_indices.add(idx)
                    else:
                        failed_indices.add(idx)
            print(f"Resuming: {len(completed_indices)} successful, {len(failed_indices)} failed (will retry)")
        except (json.JSONDecodeError, KeyError):
            print(f"Warning: Could not parse {output_file}, starting fresh")
            results = []
            completed_indices = set()
            failed_indices = set()
    else:
        print("Starting fresh (not resuming)")

    if max_samples:
        prompts = prompts[:max_samples]

    # Filter out completed prompts, but include failed ones for retry
    pending_prompts = [p for p in prompts if p["index"] not in completed_indices]
    print(f"Processing {len(pending_prompts)} pending prompts ({len(failed_indices)} retries)")

    # Process one at a time (API calls)
    for item in tqdm(pending_prompts, desc=f"Running {model_name}"):
        idx = item["index"]
        prompt = item["prompt"]
        is_retry = idx in failed_indices

        try:
            response = run_single_inference(
                model_name, prompt, system_prompt, temperature, api_base=api_base
            )

            parsed, final_answer = parse_json_response(response)
            new_result = {
                "index": idx,
                "raw_response": response,
                "final_answer": final_answer,
                "parsed_prediction": parsed,
                "success": parsed is not None
            }

        except Exception as e:
            print(f"\nError on index {idx}: {e}")
            new_result = {
                "index": idx,
                "raw_response": None,
                "parsed_prediction": None,
                "success": False,
                "error": str(e)
            }

        # Replace failed entry or append new one
        if is_retry:
            for i, r in enumerate(results):
                if r["index"] == idx:
                    results[i] = new_result
                    break
        else:
            results.append(new_result)

        # Save after each sample
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)

    print(f"\nResults saved to {output_file}")

    # Print summary
    successful = sum(1 for r in results if r.get("success", False))
    failed_now = sum(1 for r in results if not r.get("success", False))
    print(f"Success rate: {successful}/{len(results)} ({100*successful/len(results):.1f}%)")
    if failed_now > 0:
        print(f"Still failed: {failed_now} (run again to retry)")

    return results


def main():
    parser = argparse.ArgumentParser(description="Run LLM inference for TPN prediction via LiteLLM")
    parser.add_argument("--model", choices=list(MODELS.keys()), default="gpt5",
                        help="Model to run inference with (default: gpt5)")
    parser.add_argument("--model_id", type=str, default=None,
                        help="Any LiteLLM model string (e.g. 'openai/gpt-4o' or a proxy alias); overrides --model")
    parser.add_argument("--api_base", type=str, default=None,
                        help="Custom API base URL (e.g. your LiteLLM proxy)")
    parser.add_argument("--prompt_type", choices=["reasoning", "simple"], default="reasoning",
                        help="Prompt type to use (default: reasoning)")
    parser.add_argument("--prompts_file", type=str, default=None,
                        help="Custom prompts file path (overrides --prompt_type)")
    parser.add_argument("--max_samples", type=int, default=500,
                        help="Max number of samples to process (default: 500)")
    parser.add_argument("--temperature", type=float, default=0.3,
                        help="Sampling temperature (higher=more random, not used for reasoning models)")
    parser.add_argument("--system_prompt", type=str, default=SYSTEM_PROMPT_FILE,
                        help=f"Path to system prompt file (default: {SYSTEM_PROMPT_FILE})")
    parser.add_argument("--no_guidelines", action="store_true",
                        help="Skip system prompt / guidelines entirely")
    parser.add_argument("--suffix", type=str, default="",
                        help="Suffix for output filename")
    parser.add_argument("--no_resume", action="store_true",
                        help="Start fresh, don't resume from existing results file")

    args = parser.parse_args()

    # A free-form --model_id bypasses the registry (non-reasoning defaults)
    if args.model_id:
        key = re.sub(r"[^A-Za-z0-9._-]+", "-", args.model_id)
        MODELS[key] = {"litellm_id": args.model_id, "reasoning": False}
        model_key = key
    else:
        model_key = args.model

    # Determine prompts file
    if args.prompts_file:
        prompts_file = args.prompts_file
    else:
        prompts_file = PROMPTS_DIR + f"llm_prompts_{args.prompt_type}.json"

    # Load prompts
    prompts = load_prompts(prompts_file)
    print(f"Loaded {len(prompts)} prompts from {prompts_file}")

    print(f"\n{'='*60}")
    print(f"Running inference with {model_key}")
    print(f"Temperature: {args.temperature}")
    print(f"{'='*60}\n")

    # If --no_guidelines, override system_prompt path to skip it
    system_prompt_path = "/dev/null/nonexistent" if args.no_guidelines else args.system_prompt

    run_inference(
        model_key,
        prompts,
        max_samples=args.max_samples,
        temperature=args.temperature,
        system_prompt_file=system_prompt_path,
        output_suffix=args.suffix,
        resume=not args.no_resume,
        api_base=args.api_base,
    )


if __name__ == "__main__":
    main()
