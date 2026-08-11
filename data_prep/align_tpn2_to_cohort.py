"""
Produce a TPN2.0 result file aligned with the same 1000-cohort that
Claude / GPT / Gemini are running on (indices 0-999 of llm_ground_truth.json).

Loads existing predictions from the exported TPN2.0 parquet
(config.TPN2_PREDICTIONS_PARQUET; no model re-run) and writes
results/tpn2_results_1k.json in the same LLM-style format.

Run:
    python data_prep/align_tpn2_to_cohort.py
"""

import json
import os
import sys
import math
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

PARQUET = config.TPN2_PREDICTIONS_PARQUET
GT_FILE = config.GROUND_TRUTH_FILE
OUT_FILE = os.path.join(config.RESULTS_DIR, "tpn2_results_1k.json")

N = 1000

# Same 17 nutrients as the LLM prompts/ground-truth (vars_3 + GIR)
LLM_NUTRIENTS = ['FatDose', 'AADose', 'DexDoseEquiTotal', 'GIR', 'Sodium', 'Potassium',
                 'Chloride', 'Acetate', 'Calcium', 'Phosphate', 'Magnesium', 'Zinc',
                 'Copper', 'Selenium', 'Levocar', 'Famotidine', 'MVITotal']


def main():
    print(f"Loading GT from {GT_FILE}")
    with open(GT_FILE) as f:
        gt = json.load(f)
    gt_n = [g for g in gt if g['index'] < N]
    print(f"  GT first {N} entries: {len(gt_n)}")

    key_to_idx = {(int(g['mrn']), str(g['date_ordered'])): g['index'] for g in gt_n}

    print(f"\nLoading predictions parquet: {PARQUET}")
    df = pd.read_parquet(PARQUET)
    df['_key'] = list(zip(df['MedicalRecordNum'].astype(int),
                          df['DateOrdered'].astype(str)))
    matched = df[df['_key'].isin(key_to_idx)].copy()
    matched['llm_index'] = matched['_key'].map(key_to_idx)
    # If multiple rows share the same key, keep the first
    matched = matched.drop_duplicates(subset='llm_index', keep='first')
    print(f"  Matched {len(matched)} / {len(gt_n)} cohort rows in parquet")

    missing = [g['index'] for g in gt_n if g['index'] not in set(matched['llm_index'])]
    if missing:
        print(f"  WARNING: {len(missing)} cohort indices have no parquet row "
              f"(non-neonatal MRNs or filtered by Chloride/NA). First 5: {missing[:5]}")

    matched_by_idx = matched.set_index('llm_index')
    results = []
    for g in gt_n:
        idx = g['index']
        if idx not in matched_by_idx.index:
            results.append({
                'index': idx, 'raw_response': None, 'final_answer': None,
                'parsed_prediction': None, 'success': False,
                'error': 'No matching row in TPN2.0 parquet (likely non-neonatal or NA-filtered)',
            })
            continue
        row = matched_by_idx.loc[idx]
        pred = {}
        for n in LLM_NUTRIENTS:
            col = n + '_pred'
            if col in row.index:
                v = row[col]
                pred[n] = None if (v is None or (isinstance(v, float) and math.isnan(v))) else float(v)
            else:
                pred[n] = None
        results.append({
            'index': idx, 'raw_response': None, 'final_answer': None,
            'parsed_prediction': pred,
            'success': all(v is not None for v in pred.values()),
        })

    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
    with open(OUT_FILE, 'w') as f:
        json.dump(results, f, indent=2)
    success = sum(1 for r in results if r['success'])
    print(f"\nWrote {OUT_FILE}: {len(results)} entries ({success} fully populated)")
    print(f"\nNext: python evaluation/score_predictions.py --results {OUT_FILE}")


if __name__ == "__main__":
    main()
