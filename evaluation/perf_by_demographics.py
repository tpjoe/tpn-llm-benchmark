"""
Stratified performance of GPT-5.4 (zero-shot, random-1k_seed42 cohort) by
gender and race.

Uses the detailed CSV from secure_llm_analysis to read per-sample scaled
predictions, joins with the source CSV to get OMOP demographics, then
computes r_sample, r_nutrient (per-nutrient r averaged across nutrients),
and MAE per stratum.

Run:
    python perf_by_demo.py
"""

import os
import json
import argparse
import pandas as pd
import numpy as np
from scipy.stats import pearsonr

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

DETAIL = config.LLM_DETAIL_RANDOM1K
SOURCE = config.RAW_DATA_FILE

# OMOP concept-id labels
GENDER = {
    'gender_concept_id_8507': 'Male',
    'gender_concept_id_8532': 'Female',
    'gender_concept_id_0':    'Unknown / other',
}
RACE = {
    'race_concept_id_8515': 'Asian',
    'race_concept_id_8516': 'Black or African American',
    'race_concept_id_8527': 'White',
    'race_concept_id_8557': 'Native Hawaiian / Pacific Islander',
    'race_concept_id_8657': 'American Indian / Alaska Native',
    'race_concept_id_0':    'Unknown / other',
}

NUTRIENTS = ['FatDose', 'AADose', 'DexDoseEquiTotal', 'GIR', 'Acetate', 'Calcium',
             'Copper', 'Famotidine', 'Levocar', 'Magnesium', 'MVITotal', 'Phosphate',
             'Potassium', 'Selenium', 'Sodium', 'Zinc', 'Chloride']


def vectorized_r_per_sample(pred, gt):
    """Per-sample Pearson r across nutrients (scaled). Same as secure_llm_analysis."""
    pm = pred.mean(axis=1, keepdims=True)
    gm = gt.mean(axis=1, keepdims=True)
    ps = pred.std(axis=1, keepdims=True)
    gs = gt.std(axis=1, keepdims=True)
    denom = (ps * gs).squeeze()
    denom = np.where(denom == 0, 1e-10, denom)
    return ((pred - pm) * (gt - gm)).mean(axis=1) / denom


def per_nutrient_r(pred, gt, names):
    """Pearson r per nutrient (excluding Chloride, matching the project convention)."""
    rs = []
    for i, n in enumerate(names):
        if n == 'Chloride':
            continue
        if pred[:, i].std() > 0 and gt[:, i].std() > 0:
            rs.append(pearsonr(pred[:, i], gt[:, i])[0])
    return float(np.nanmean(rs)) if rs else float('nan')


def metrics(detail_sub):
    """Return dict of n, r_sample_mean, r_nutrient_mean, dist_scaled for a sub-df."""
    if len(detail_sub) < 5:
        return None
    pred_cols = [f"{n}_pred_scaled" for n in NUTRIENTS if f"{n}_pred_scaled" in detail_sub.columns]
    gt_cols   = [c.replace('_pred_scaled', '_gt_scaled') for c in pred_cols]
    if not pred_cols:
        return None
    use_nut = [c.replace('_pred_scaled', '') for c in pred_cols]
    pred = detail_sub[pred_cols].values
    gt   = detail_sub[gt_cols].values
    mask = ~np.isnan(pred).any(axis=1) & ~np.isnan(gt).any(axis=1)
    pred, gt = pred[mask], gt[mask]
    if len(pred) < 5:
        return None
    rs = vectorized_r_per_sample(pred, gt)
    return {
        'n': int(len(pred)),
        'r_sample_mean': float(np.nanmean(rs)),
        'r_sample_sd':   float(np.nanstd(rs)),
        'r_nutrient_mean': per_nutrient_r(pred, gt, use_nut),
        'dist_scaled':   float(np.abs(pred - gt).mean()),
    }


def main():
    if not os.path.exists(DETAIL):
        raise FileNotFoundError(
            f"Missing {DETAIL}. Re-run secure_llm_analysis on the random-1k_seed42 GPT file first.")
    detail = pd.read_csv(DETAIL)
    detail['mrn'] = detail['mrn'].astype(int)
    print(f"Loaded GPT-5.4 detail rows: {len(detail)}")

    print("Loading source CSV for demographics...")
    src = pd.read_csv(SOURCE, low_memory=False)
    src['MedicalRecordNum'] = src['MedicalRecordNum'].astype(int)
    demo_cols = list(GENDER.keys()) + list(RACE.keys())
    demo_cols = [c for c in demo_cols if c in src.columns]
    demo = src.drop_duplicates('MedicalRecordNum')[['MedicalRecordNum'] + demo_cols].copy()

    joined = detail.merge(demo, left_on='mrn', right_on='MedicalRecordNum', how='left')
    print(f"Joined rows: {len(joined)}")

    # Single gender / race label per row (one-hot -> label)
    def label_from_onehot(row, mapping):
        for col, lab in mapping.items():
            if col in row and row[col] == 1:
                return lab
        return 'Unknown / other'
    joined['gender'] = joined.apply(lambda r: label_from_onehot(r, GENDER), axis=1)
    joined['race']   = joined.apply(lambda r: label_from_onehot(r, RACE), axis=1)

    print(f"\nGender counts:\n{joined['gender'].value_counts().to_string()}")
    print(f"\nRace counts:\n{joined['race'].value_counts().to_string()}")

    # Overall
    overall = metrics(joined)
    print("\n" + "=" * 80)
    print("Overall:")
    print(f"  n={overall['n']}  r_sample={overall['r_sample_mean']:.4f}±{overall['r_sample_sd']:.4f}  "
          f"r_nutrient={overall['r_nutrient_mean']:.4f}  MAE_scaled={overall['dist_scaled']:.4f}")

    # By gender
    print("\nBy gender:")
    print(f"  {'group':<35} {'n':>5}  {'r_sample':>8}  {'sd':>6}  {'r_nutrient':>10}  {'MAE':>8}")
    for g, sub in joined.groupby('gender'):
        m = metrics(sub)
        if m is None:
            print(f"  {g:<35} {len(sub):>5}  (too few)")
            continue
        print(f"  {g:<35} {m['n']:>5}  {m['r_sample_mean']:>8.4f}  {m['r_sample_sd']:>6.4f}  "
              f"{m['r_nutrient_mean']:>10.4f}  {m['dist_scaled']:>8.4f}")

    # By race
    print("\nBy race:")
    print(f"  {'group':<35} {'n':>5}  {'r_sample':>8}  {'sd':>6}  {'r_nutrient':>10}  {'MAE':>8}")
    for g, sub in joined.groupby('race'):
        m = metrics(sub)
        if m is None:
            print(f"  {g:<35} {len(sub):>5}  (too few)")
            continue
        print(f"  {g:<35} {m['n']:>5}  {m['r_sample_mean']:>8.4f}  {m['r_sample_sd']:>6.4f}  "
              f"{m['r_nutrient_mean']:>10.4f}  {m['dist_scaled']:>8.4f}")

    # Save to CSV
    out_rows = [{'stratum_kind': 'overall', 'group': 'all', **overall}]
    for kind, key in [('gender', 'gender'), ('race', 'race')]:
        for g, sub in joined.groupby(key):
            m = metrics(sub)
            if m is None: continue
            out_rows.append({'stratum_kind': kind, 'group': g, **m})
    out_df = pd.DataFrame(out_rows)
    out_path = os.path.join(config.ANALYSIS_DIR, "gpt54_perf_by_demographics.csv")
    out_df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
