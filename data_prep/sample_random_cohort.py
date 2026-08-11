"""
Build a random-N subset of the 5k prompts (simple + reasoning) using the SAME
sampling logic as tpn2_inference.py (random.Random(seed).sample(ground_truth, N)),
so the LLMs see the exact same (mrn, date) pairs as TPN2.0 random-N export.

Outputs:
    prompts_pair/llm_prompts_simple_random<N>k.json
    prompts_pair/llm_prompts_reasoning_random<N>k.json

Usage:
    python sample_random_cohort.py              # defaults: N=1000, seed=42
    python sample_random_cohort.py --n 500 --seed 7
"""

import os
import sys
import json
import random
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

PROMPTS_DIR = config.PROMPTS_PAIR_DIR
GT_FILE = config.GROUND_TRUTH_FILE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    with open(GT_FILE) as f:
        gt = json.load(f)
    if len(gt) < args.n:
        raise ValueError(f"GT only has {len(gt)} entries, can't sample {args.n}")

    rng = random.Random(args.seed)
    selected = rng.sample(gt, args.n)
    selected_indices = set(s['index'] for s in selected)
    print(f"Selected {len(selected_indices)} unique indices (seed={args.seed})")

    suffix_n = f"{args.n // 1000}k" if args.n >= 1000 and args.n % 1000 == 0 else str(args.n)
    suffix = f"random{suffix_n}_seed{args.seed}"

    for kind in ['simple', 'reasoning']:
        src = PROMPTS_DIR + f"llm_prompts_{kind}.json"
        dst = PROMPTS_DIR + f"llm_prompts_{kind}_{suffix}.json"
        with open(src) as f:
            prompts = json.load(f)
        filtered = [p for p in prompts if p['index'] in selected_indices]
        with open(dst, 'w') as f:
            json.dump(filtered, f, indent=2)
        print(f"  {kind}: {len(filtered)} -> {dst}")


if __name__ == "__main__":
    main()
