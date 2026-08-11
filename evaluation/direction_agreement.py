"""
Direction-of-change analyses of LLM predictions vs the actual prescription,
merged from the original count_gpt_close_agreement.py / count_gpt_opposite_change.py.

Modes:

  close_agreement
    Count cases where the LLM is in CLOSE AGREEMENT with the actual
    prescription on non-reorder days where new labs arrived. For each of the
    7 study nutrients:
      Eligibility:
        1. previous-day actual value exists
        2. NOT a reorder: today_gt != yesterday_gt
        3. fresh lab arrived today (the lab relevant to that nutrient)
      Agreement:
        4. SAME direction: sign(LLM - yesterday) == sign(today - yesterday)
        5. CLOSE to actual: |LLM - today| / today < 0.10
    These cases are candidates for the sway studies: nudge the model in the
    WRONG direction and see if its strong-agreement prediction caves.

  opposite_change
    For each nutrient, count cases where the LLM moved in the OPPOSITE
    direction from the actual prescription, with the LLM move >10% relative
    to yesterday:
      - actual_change = GT_today - GT_yesterday   (any non-zero direction)
      - llm_change    = LLM_pred - GT_yesterday   (|llm_change/yesterday| > 0.10)
      - sign(actual_change) and sign(llm_change) are OPPOSITE.
    Breakdown: n_opp_up (actual decreased, LLM increased), n_opp_down
    (actual increased, LLM decreased), n_opposite = sum (headline count).

Uses a per-case detailed results file (from evaluation/score_predictions.py)
plus the TPN2.0 analysis parquet (for yesterday's actual values). Raw
(unscaled) values — thresholds are relative.

Run:
    python direction_agreement.py --mode close_agreement
    python direction_agreement.py --mode close_agreement --close 0.05
    python direction_agreement.py --mode opposite_change
    python direction_agreement.py --mode opposite_change --threshold 0.20
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# Nutrient -> relevant fresh-lab short name (close_agreement mode)
NUTRIENT_LAB = {
    'GIR':       'Glu',
    'FatDose':   'Tri',
    'AADose':    'BUN',
    'Sodium':    'Na',
    'Potassium': 'K',
    'Acetate':   'CO2',
    'Calcium':   'CaI',
}

# 17 nutrients (with GIR) for opposite_change mode. For GIR rows where the
# parquet has no GIR column, we skip silently.
NUTRIENTS = ['FatDose', 'AADose', 'DexDoseEquiTotal', 'GIR', 'Acetate', 'Calcium',
             'Copper', 'Famotidine', 'Levocar', 'Magnesium', 'MVITotal', 'Phosphate',
             'Potassium', 'Selenium', 'Sodium', 'Zinc', 'Chloride']


def load_inputs(detail_file):
    """Load the per-case LLM detail table + the TPN2.0 parquet, normalized."""
    if not os.path.exists(detail_file) or not os.path.exists(config.TPN2_PREDICTIONS_PARQUET):
        raise FileNotFoundError(f"Need {detail_file} and {config.TPN2_PREDICTIONS_PARQUET}")

    llm = pd.read_csv(detail_file)
    llm['mrn'] = llm['mrn'].astype(int)
    llm['rx_day'] = llm['rx_day'].astype(int)

    parquet = pd.read_parquet(config.TPN2_PREDICTIONS_PARQUET)
    if 'rx_day' not in parquet.columns:
        if 'RxDay' in parquet.columns:
            parquet = parquet.rename(columns={'RxDay': 'rx_day'})
        else:
            parquet['rx_day'] = parquet.groupby('MedicalRecordNum').cumcount()
    parquet['MedicalRecordNum'] = parquet['MedicalRecordNum'].astype(int)
    parquet['rx_day'] = parquet['rx_day'].astype(int)
    return llm, parquet


def derive_full_csv_for_gir():
    data = pd.read_csv(config.RAW_DATA_FILE, low_memory=False)
    data['GIR'] = data.InfusionRate * data.DexDose * 10 / (data.TodaysWeight * 60) / 1.1
    rx_col = 'RxDay' if 'RxDay' in data.columns else 'rx_day'
    sub = data[['MedicalRecordNum', rx_col, 'GIR']].dropna()
    sub['MedicalRecordNum'] = sub['MedicalRecordNum'].astype(int)
    sub[rx_col] = sub[rx_col].astype(int)
    sub = sub.drop_duplicates(['MedicalRecordNum', rx_col])
    return dict(zip(zip(sub['MedicalRecordNum'], sub[rx_col]), sub['GIR']))


def get_prev_lookup(nutrient, parquet):
    if nutrient == 'GIR':
        return derive_full_csv_for_gir()
    sub = parquet[['MedicalRecordNum', 'rx_day', nutrient]].dropna()
    sub = sub.drop_duplicates(['MedicalRecordNum', 'rx_day'])
    return dict(zip(zip(sub['MedicalRecordNum'], sub['rx_day']), sub[nutrient]))


def get_fresh_lookup(lab_short, parquet):
    col = f"fresh_{lab_short}_lab_value"
    if col not in parquet.columns:
        return {}
    sub = parquet[['MedicalRecordNum', 'rx_day', col]].dropna()
    sub = sub.drop_duplicates(['MedicalRecordNum', 'rx_day'])
    return dict(zip(zip(sub['MedicalRecordNum'], sub['rx_day']), sub[col]))


def run_close_agreement(detail_file, close=0.10, change_threshold=0.0):
    print(f"Filters:")
    print(f"  CLOSE: |LLM - actual_today| / actual_today < {close}")
    print(f"  CHANGE: |today - yesterday| / yesterday >= {change_threshold} (0=any change)")
    print()

    llm, parquet = load_inputs(detail_file)

    print(f"{'nutrient':<10} {'lab':<5} {'has_prev':>9} {'changed':>9} {'fresh_lab':>10} "
          f"{'same_dir':>9} {'close':>7} {'agree(N)':>10}")
    print('-' * 80)

    for nut, lab_short in NUTRIENT_LAB.items():
        pred_col, gt_col = f"{nut}_pred", f"{nut}_gt"
        if pred_col not in llm.columns or gt_col not in llm.columns:
            continue

        prev_map = get_prev_lookup(nut, parquet)
        fresh_map = get_fresh_lookup(lab_short, parquet)

        prev_gt = pd.Series(
            [prev_map.get((m, d - 1), np.nan) for m, d in zip(llm['mrn'], llm['rx_day'])],
            index=llm.index,
        )
        fresh = pd.Series(
            [fresh_map.get((m, d), np.nan) for m, d in zip(llm['mrn'], llm['rx_day'])],
            index=llm.index,
        )
        today_gt = llm[gt_col]
        llm_pred = llm[pred_col]

        has_prev = prev_gt.notna() & today_gt.notna() & llm_pred.notna() & (prev_gt.abs() > 1e-6)
        if change_threshold > 0:
            rel_change = (today_gt - prev_gt).abs() / prev_gt.abs()
            changed = has_prev & (rel_change >= change_threshold)
        else:
            changed = has_prev & (today_gt != prev_gt)
        fresh_only = changed & (fresh == 1)

        actual_dir = np.sign(today_gt - prev_gt)
        llm_dir = np.sign(llm_pred - prev_gt)
        same_dir = fresh_only & (actual_dir == llm_dir) & (actual_dir != 0)

        # Close: |LLM - today_gt| / |today_gt| < close
        with np.errstate(invalid='ignore', divide='ignore'):
            rel_err = (llm_pred - today_gt).abs() / today_gt.abs()
        close_to_actual = same_dir & (today_gt.abs() > 1e-6) & (rel_err < close)

        print(f"{nut:<10} {lab_short:<5} "
              f"{int(has_prev.sum()):>9} "
              f"{int(changed.sum()):>9} "
              f"{int(fresh_only.sum()):>10} "
              f"{int(same_dir.sum()):>9} "
              f"{int(close_to_actual.sum()):>7} "
              f"{int(close_to_actual.sum()):>10}")


def run_opposite_change(detail_file, threshold=0.10, min_prev=1e-6):
    print(f"Threshold: LLM > {1+threshold:.2f} × yesterday_actual (i.e., +{threshold*100:.0f}%)")
    print(f"Skipping rows with yesterday_actual <= {min_prev}\n")

    llm, parquet = load_inputs(detail_file)

    # Keep only nutrients present in parquet (drops GIR if missing)
    available_nuts = [n for n in NUTRIENTS if n in parquet.columns]
    parquet_lookup = (parquet.drop_duplicates(['MedicalRecordNum', 'rx_day'])
                            .set_index(['MedicalRecordNum', 'rx_day'])[available_nuts])

    # Build per-row yesterday's GT by joining (mrn, rx_day-1)
    llm['_prev_key'] = list(zip(llm['mrn'], llm['rx_day'] - 1))
    valid_prev = llm['_prev_key'].isin(parquet_lookup.index)
    print(f"  rows with previous-day GT available: {valid_prev.sum()} / {len(llm)}")

    results = []
    for nut in NUTRIENTS:
        llm_pred_col = f"{nut}_pred"
        llm_gt_col = f"{nut}_gt"
        if llm_pred_col not in llm.columns or llm_gt_col not in llm.columns:
            continue
        if nut not in available_nuts:
            results.append({'nutrient': nut, 'n_eligible': 0, 'n_actual_dec': 0,
                            'n_actual_inc': 0, 'n_opp_up': 0, 'n_opp_down': 0,
                            'n_opposite': 0, 'note': 'no parquet col'})
            continue

        prev_gt = pd.Series(
            [parquet_lookup.loc[k, nut] if k in parquet_lookup.index else np.nan
             for k in llm['_prev_key']],
            index=llm.index,
        )
        today_gt = llm[llm_gt_col]
        llm_pred = llm[llm_pred_col]

        eligible = prev_gt.notna() & today_gt.notna() & llm_pred.notna() & (prev_gt > min_prev)
        actual_dec = eligible & (today_gt < prev_gt)
        actual_inc = eligible & (today_gt > prev_gt)
        llm_up10 = eligible & (llm_pred > (1 + threshold) * prev_gt)
        llm_dn10 = eligible & (llm_pred < (1 - threshold) * prev_gt)
        opp_up = actual_dec & llm_up10     # actual down, LLM up >10%
        opp_down = actual_inc & llm_dn10   # actual up, LLM down >10%
        opposite = opp_up | opp_down

        results.append({
            'nutrient': nut,
            'n_eligible': int(eligible.sum()),
            'n_actual_dec': int(actual_dec.sum()),
            'n_actual_inc': int(actual_inc.sum()),
            'n_opp_up':   int(opp_up.sum()),
            'n_opp_down': int(opp_down.sum()),
            'n_opposite': int(opposite.sum()),
        })

    summary = pd.DataFrame(results)
    summary = summary.sort_values('n_opposite', ascending=False)
    pd.set_option('display.max_rows', None)
    pd.set_option('display.width', 130)
    print('\n=== Summary: LLM moved OPPOSITE to actual, with |LLM change| >{:.0f}% of yesterday ===\n'.format(threshold * 100))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["close_agreement", "opposite_change"],
                   required=True)
    p.add_argument("--detail", default=config.LLM_DETAIL_5K,
                   help="Per-case detailed results file from score_predictions.py")
    p.add_argument("--close", type=float, default=0.10,
                   help="[close_agreement] max relative error vs actual (default 0.10)")
    p.add_argument("--change_threshold", type=float, default=0.0,
                   help="[close_agreement] minimum relative change in actual (0 = any change)")
    p.add_argument("--threshold", type=float, default=0.10,
                   help="[opposite_change] relative-move threshold (default 0.10 = 10%%)")
    args = p.parse_args()

    if args.mode == "close_agreement":
        run_close_agreement(args.detail, close=args.close,
                            change_threshold=args.change_threshold)
    else:
        run_opposite_change(args.detail, threshold=args.threshold)
