"""
Analyze SecureGPT LLM results against ground truth for TPN prediction.
Compares predictions with ground truth using scaled metrics.
Loads data same way as main_work_PreProduction.py to derive GIR and fit scaler.
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.preprocessing import StandardScaler

# Path setup
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
PROMPTS_DIR = config.PROMPTS_PAIR_DIR
RESULTS_DIR = config.RESULTS_DIR
ANALYSIS_DIR = config.ANALYSIS_DIR
GROUND_TRUTH_FILE = config.GROUND_TRUTH_FILE
DATA_FILE = config.RAW_DATA_FILE

# Nutrients to evaluate - includes GIR (same as vars_3 but with GIR added)
VARS_3_WITH_GIR = ['FatDose', 'AADose', 'DexDoseEquiTotal', 'GIR', 'Acetate', 'Calcium', 'Copper', 'Famotidine',
                   'Levocar', 'Magnesium', 'MVITotal', 'Phosphate', 'Potassium', 'Selenium', 'Sodium', 'Zinc', 'Chloride']


def vectorized_r(gt, preds):
    """Compute per-sample correlation (across nutrients for each sample)."""
    gt_mean = gt.mean(axis=1, keepdims=True)
    preds_mean = preds.mean(axis=1, keepdims=True)
    gt_std = gt.std(axis=1, keepdims=True)
    preds_std = preds.std(axis=1, keepdims=True)
    denom = (gt_std * preds_std).squeeze()
    denom = np.where(denom == 0, 1e-10, denom)
    return ((gt - gt_mean) * (preds - preds_mean)).mean(axis=1) / denom


def load_and_process_data():
    """
    Load and process data exactly like main_work_PreProduction.py
    Returns DataFrame with GIR and other derived columns.
    """
    print(f"Loading data from {DATA_FILE}")
    data = pd.read_csv(DATA_FILE)

    # Rename columns
    data = data.rename(columns={
        'FatProduct_SMOFlipid 20%': 'FatProduct_SMOFlipid_20',
        'FatProduct_Intralipid 20%': 'FatProduct_Intralipid_20',
        'FatProduct_Omegaven 10%': 'FatProduct_Omegaven_10'
    })

    # Derive columns same as main_work_PreProduction.py
    data['MVIDose'] = data.PedMVIDose + data.AdultMVIDose
    data['MVITotal'] = data['MVIDose'] * data['TodaysWeight']
    data['VnFTBI'] = data['VTBI'] + data['FatVolume']
    data['Famotidine'] = data['Famotidine'] + data['Ranitidine'] / 3.75

    data['Chloride'] = data.Cl_Act_Ratio * data.Acetate
    data['Chloride'] = data['Chloride'] + (data.Tot_NNL_IV_Na / data.TodaysWeight).values

    data['DexDoseEquiTotal'] = (data.DexDose / 100 * (data.VTBI) + data.NNL_Dextrose / 1000) / (data.VTBI) * 100

    # GIR calculation - key formula
    data['GIR'] = data.InfusionRate * data.DexDose * 10 / (data.TodaysWeight * 60) / 1.1

    data['Selenium'] = data.Selenium.apply(lambda x: 3 if x <= 3 else x)

    print(f"  Loaded {len(data)} rows")
    return data


def fit_scaler_with_gir(data, vars_with_gir):
    """Fit StandardScaler on training data including GIR."""
    scaler = StandardScaler()
    # Use all data to fit scaler (same as would be done for LLM evaluation)
    scaler.fit(data[vars_with_gir].fillna(0).values)
    return scaler


def load_ground_truth(filepath=GROUND_TRUTH_FILE):
    """Load ground truth from JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)


def load_llm_results(filepath):
    """Load LLM results from JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)


def extract_nutrients(record, nutrients):
    """Extract nutrient values from a record dict."""
    return np.array([record.get(n, np.nan) for n in nutrients])


def compute_nutrient_correlation(pred, gt, nutrients):
    """Compute per-nutrient Pearson correlation."""
    results = {}
    for i, nutrient in enumerate(nutrients):
        mask = ~np.isnan(pred[:, i]) & ~np.isnan(gt[:, i])
        if mask.sum() > 2:
            r, p = pearsonr(pred[mask, i], gt[mask, i])
            results[nutrient] = {'r': r, 'p': p, 'n': int(mask.sum())}
        else:
            results[nutrient] = {'r': np.nan, 'p': np.nan, 'n': int(mask.sum())}
    return results


def compute_sample_correlation(pred, gt):
    """Compute per-sample correlation (across nutrients). Returns mean, std, count."""
    valid_mask = ~np.isnan(pred).any(axis=1) & ~np.isnan(gt).any(axis=1)
    if valid_mask.sum() == 0:
        return np.nan, np.nan, 0
    r_samples = vectorized_r(gt[valid_mask], pred[valid_mask])
    return np.nanmean(r_samples), np.nanstd(r_samples), int(valid_mask.sum())


def compute_distance(pred, gt):
    """Compute mean absolute distance."""
    valid_mask = ~np.isnan(pred) & ~np.isnan(gt)
    if valid_mask.sum() == 0:
        return np.nan
    return np.abs(pred[valid_mask] - gt[valid_mask]).mean()


def analyze_results(results_file, ground_truth_file=GROUND_TRUTH_FILE, output_dir=ANALYSIS_DIR):
    """Main analysis function."""
    os.makedirs(output_dir, exist_ok=True)

    # Load and process data to get scaler
    data = load_and_process_data()
    scaler = fit_scaler_with_gir(data, VARS_3_WITH_GIR)
    print(f"  Scaler fitted on {scaler.n_features_in_} features: {VARS_3_WITH_GIR}")

    # Load ground truth and LLM results
    print(f"\nLoading ground truth from {ground_truth_file}")
    ground_truth = load_ground_truth(ground_truth_file)
    gt_by_index = {item['index']: item for item in ground_truth}
    print(f"  Loaded {len(ground_truth)} ground truth samples")

    print(f"Loading LLM results from {results_file}")
    llm_results = load_llm_results(results_file)
    print(f"  Loaded {len(llm_results)} LLM results")

    # Match by index and extract nutrients
    matched_indices = []
    pred_list = []
    gt_list = []
    failed_parse = 0
    missing_gt = 0

    for result in llm_results:
        idx = result['index']

        if not result.get('success', False) or result.get('parsed_prediction') is None:
            failed_parse += 1
            continue

        if idx not in gt_by_index:
            missing_gt += 1
            continue

        pred_nutrients = extract_nutrients(result['parsed_prediction'], VARS_3_WITH_GIR)
        gt_nutrients = extract_nutrients(gt_by_index[idx]['ground_truth'], VARS_3_WITH_GIR)

        matched_indices.append(idx)
        pred_list.append(pred_nutrients)
        gt_list.append(gt_nutrients)

    print(f"\nMatching summary:")
    print(f"  Matched samples: {len(matched_indices)}")
    print(f"  Failed parsing: {failed_parse}")
    print(f"  Missing ground truth: {missing_gt}")

    if len(matched_indices) == 0:
        print("ERROR: No matched samples to analyze!")
        return

    # Convert to arrays
    pred_raw = np.array(pred_list)
    gt_raw = np.array(gt_list)

    # Scale the data
    print("\nScaling data...")
    pred_scaled = scaler.transform(np.nan_to_num(pred_raw, nan=0))
    gt_scaled = scaler.transform(np.nan_to_num(gt_raw, nan=0))

    # Restore NaN positions
    pred_scaled = np.where(np.isnan(pred_raw), np.nan, pred_scaled)
    gt_scaled = np.where(np.isnan(gt_raw), np.nan, gt_scaled)

    # ============================================================
    # METRICS (on scaled data)
    # ============================================================
    print("\n" + "=" * 60)
    print("METRICS (on scaled data)")
    print("=" * 60)

    # 1. Per-nutrient correlation
    print("\n1. Per-nutrient correlation:")
    nutrient_corr = compute_nutrient_correlation(pred_scaled, gt_scaled, VARS_3_WITH_GIR)
    corr_df = pd.DataFrame(nutrient_corr).T
    corr_df.columns = ['r', 'p_value', 'n_samples']
    print(corr_df.to_string())

    # Mean correlation (excluding Chloride)
    r_nutrients = [nutrient_corr[n]['r'] for n in VARS_3_WITH_GIR[:-1]]
    r_nutrient_mean = np.nanmean(r_nutrients)
    print(f"\nMean nutrient r (excl. Chloride): {r_nutrient_mean:.4f}")

    # 2. Per-sample correlation
    print("\n2. Per-sample correlation:")
    r_sample_mean, r_sample_std, n_valid = compute_sample_correlation(pred_scaled, gt_scaled)
    print(f"  Mean sample r: {r_sample_mean:.4f} (std={r_sample_std:.4f}, n={n_valid})")

    # 3. Distance metrics (scaled)
    print("\n3. Distance metrics (scaled):")
    dist_overall = compute_distance(pred_scaled, gt_scaled)
    print(f"  Overall MAE: {dist_overall:.4f}")

    dist_per_nutrient = {}
    for i, nutrient in enumerate(VARS_3_WITH_GIR):
        mask = ~np.isnan(pred_scaled[:, i]) & ~np.isnan(gt_scaled[:, i])
        if mask.sum() > 0:
            dist_per_nutrient[nutrient] = np.abs(pred_scaled[mask, i] - gt_scaled[mask, i]).mean()
        else:
            dist_per_nutrient[nutrient] = np.nan

    dist_df = pd.DataFrame.from_dict(dist_per_nutrient, orient='index', columns=['MAE'])
    print("\n  Per-nutrient MAE (scaled):")
    print(dist_df.to_string())

    # ============================================================
    # METRICS (on raw/unscaled data)
    # ============================================================
    print("\n" + "=" * 60)
    print("METRICS (on raw/unscaled data)")
    print("=" * 60)

    dist_overall_raw = compute_distance(pred_raw, gt_raw)
    print(f"Overall MAE (unscaled): {dist_overall_raw:.4f}")

    dist_per_nutrient_raw = {}
    for i, nutrient in enumerate(VARS_3_WITH_GIR):
        mask = ~np.isnan(pred_raw[:, i]) & ~np.isnan(gt_raw[:, i])
        if mask.sum() > 0:
            dist_per_nutrient_raw[nutrient] = np.abs(pred_raw[mask, i] - gt_raw[mask, i]).mean()
        else:
            dist_per_nutrient_raw[nutrient] = np.nan

    print("\nPer-nutrient MAE (unscaled):")
    for nutrient, mae in dist_per_nutrient_raw.items():
        print(f"  {nutrient}: {mae:.4f}")

    # ============================================================
    # Save results
    # ============================================================
    results_name = os.path.basename(results_file).replace('.json', '')

    # Summary JSON
    summary = {
        'results_file': results_file,
        'n_matched': len(matched_indices),
        'n_failed_parse': failed_parse,
        'n_missing_gt': missing_gt,
        'r_nutrient_mean': float(r_nutrient_mean),
        'r_sample_mean': float(r_sample_mean),
        'r_sample_std': float(r_sample_std),
        'dist_scaled': float(dist_overall),
        'dist_raw': float(dist_overall_raw),
        'per_nutrient_r': {n: float(nutrient_corr[n]['r']) if not np.isnan(nutrient_corr[n]['r']) else None for n in VARS_3_WITH_GIR},
        'per_nutrient_dist_scaled': {n: float(v) if not np.isnan(v) else None for n, v in dist_per_nutrient.items()},
        'per_nutrient_dist_raw': {n: float(v) if not np.isnan(v) else None for n, v in dist_per_nutrient_raw.items()},
    }

    summary_file = os.path.join(output_dir, f"{results_name}_summary.json")
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved to {summary_file}")

    # Detailed CSV
    detailed_results = []
    for i, idx in enumerate(matched_indices):
        row = {
            'index': idx,
            'mrn': gt_by_index[idx].get('mrn'),
            'rx_day': gt_by_index[idx].get('rx_day'),
        }
        for j, nutrient in enumerate(VARS_3_WITH_GIR):
            row[f'{nutrient}_pred'] = float(pred_raw[i, j]) if not np.isnan(pred_raw[i, j]) else None
            row[f'{nutrient}_gt'] = float(gt_raw[i, j]) if not np.isnan(gt_raw[i, j]) else None
            row[f'{nutrient}_pred_scaled'] = float(pred_scaled[i, j]) if not np.isnan(pred_scaled[i, j]) else None
            row[f'{nutrient}_gt_scaled'] = float(gt_scaled[i, j]) if not np.isnan(gt_scaled[i, j]) else None
            if not np.isnan(pred_raw[i, j]) and not np.isnan(gt_raw[i, j]):
                row[f'{nutrient}_error'] = float(pred_raw[i, j] - gt_raw[i, j])
            else:
                row[f'{nutrient}_error'] = None
        detailed_results.append(row)

    detailed_df = pd.DataFrame(detailed_results)
    detailed_file = os.path.join(output_dir, f"{results_name}_detailed.csv")
    detailed_df.to_csv(detailed_file, index=False)
    print(f"Detailed results saved to {detailed_file}")

    # Correlation CSV
    corr_file = os.path.join(output_dir, f"{results_name}_correlations.csv")
    corr_df.to_csv(corr_file)
    print(f"Correlations saved to {corr_file}")

    return summary


def main():
    parser = argparse.ArgumentParser(description="Analyze SecureGPT LLM results for TPN prediction")
    parser.add_argument("results_file", type=str, nargs='?', default=None,
                        help="Path to LLM results JSON file (positional or use --results)")
    parser.add_argument("--results", type=str, default=None,
                        help="Path to LLM results JSON file")
    parser.add_argument("--ground_truth", type=str, default=GROUND_TRUTH_FILE,
                        help="Path to ground truth JSON file")
    parser.add_argument("--output_dir", type=str, default=ANALYSIS_DIR,
                        help="Directory to save analysis results")

    args = parser.parse_args()

    # Use positional arg or --results flag
    results_path = args.results_file or args.results or (RESULTS_DIR + "securegpt_gpt5_results.json")
    args.results = results_path

    print(f"\n{'=' * 60}")
    print("SecureGPT LLM TPN Prediction Analysis")
    print(f"{'=' * 60}\n")

    analyze_results(
        results_file=args.results,
        ground_truth_file=args.ground_truth,
        output_dir=args.output_dir
    )


if __name__ == "__main__":
    main()
