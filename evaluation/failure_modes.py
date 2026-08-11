"""
Failure-mode taxonomy on the random-1k_seed42 cohort.

10 rule-based, fully-deterministic tags computed per case for BOTH GPT-5.4
(zero-shot) and TPN2.0:

  T1  wrong_direction      : Pred moves opposite to actual day-over-day change
                             by ≥10% of yesterday's value (any major nutrient).
  T2  over_shoot           : Pred > 2× actual on any major nutrient (gt > 0.01).
  T3  under_shoot          : Pred < 0.5× actual on any major nutrient (gt > 0.01).
  T4  omitted_component    : Pred ≤ 0.01 when actual > 0.01 on ANY of 17 nuts.
  T5  added_component      : Pred > 0.01 when actual ≤ 0.01 on ANY of 17 nuts.
  T6  stale_copy           : Pred ≈ yesterday's prescription on every major
                             nutrient (within 5%) but actual changed on at
                             least one major nutrient by ≥10%.
  T7  safety_violation     : Any pharmacy/physical compliance check fails
                             (osmolarity, Ca-PO4 curve, ion balance, K/Ca/Dex
                             concentration caps, AA/acetate).
  T8  early_dol            : day_since_birth ≤ 3.
  T9  no_prior_order       : This is the patient's first day with TPN data in
                             the cohort (no prior order to anchor on).
  T10 gir_out_of_range     : Predicted GIR < 4 or > 14 mg/kg/min.

Major nutrients = FatDose, AADose, DexDoseEquiTotal, Sodium, Potassium,
                  Acetate, Calcium.

Reads:
  results_analysis/llm_gpt54_results_zeroshot_nocontext_random1k_seed42_detailed.csv
  results_analysis/tpn2_results_1k_random_seed42_detailed.csv
  the raw TPN table (config.RAW_DATA_FILE)  (for patient metadata + prior-day lookup)
  prompts_pair/llm_ground_truth.json     (for index → mrn/date_ordered mapping)
  CapoCurveEvaluator from the server-side TPN2.0 production code  (Ca-PO4 safety check)

Writes:
  results_analysis/gpt54_vs_tpn2_failure_tags.csv
  results_analysis/gpt54_vs_tpn2_failure_tags_summary.csv
  plots/failure_tag_comparison.png
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

# Compliance helpers
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from compliance import cal_chloride, get_AACompliance, get_osm, Ca_mg_to_Eq, load_capo_evaluator
ANALYSIS  = config.ANALYSIS_DIR
SOURCE    = config.RAW_DATA_FILE
GT_JSON   = config.GROUND_TRUTH_FILE

GPT_DETAIL = config.LLM_DETAIL_RANDOM1K
TPN_DETAIL = config.TPN2_DETAIL_RANDOM1K
OUT_PER_CASE = ANALYSIS + "gpt54_vs_tpn2_failure_tags.csv"
OUT_SUMMARY  = ANALYSIS + "gpt54_vs_tpn2_failure_tags_summary.csv"
OUT_PLOT     = os.path.join(config.PLOTS_DIR, "failure_tag_comparison.png")

MAJOR = ['FatDose','AADose','DexDoseEquiTotal','Sodium','Potassium','Acetate','Calcium']
ALL_NUTS = MAJOR + ['Phosphate','Magnesium','Zinc','Copper','Selenium',
                    'Famotidine','Levocar','MVITotal','Chloride']
SAFETY_TOL = 1e-3   # call a dose "zero" if ≤ this

TAG_LABELS = {
    "omitted_component":       "Omitted nutrient\n(needed >0, gave 0)",
    "safety_violation":        "Safety constraint\nviolated",
    "round_number_bias":       "Round-number bias\n(≥5/7 nutrients .0 or .5)",
    "max_value_clipped":       "Hit textbook max\nwhen actual is below",
    "canonical_starting_dose": "Canonical starter\n(≥3 textbook defaults)",
    "exact_prior_copy":        "Copied prior order\n(≥4/7 nutrients exact)",
    "predicted_phos_zero":     "Phosphate predicted\nexactly 0",
    "default_mvi":             "MVI = textbook fixed\n(2.0, 5.0, or 10.0)",
}
TAG_ORDER = list(TAG_LABELS.keys())


# ----------------------------------------------------------------------
# Prior-day lookup from the source CSV
# ----------------------------------------------------------------------
def build_prior_lookup(source_csv):
    print(f"Loading source CSV: {source_csv}")
    src = pd.read_csv(source_csv, low_memory=False)
    # Synthesise DexDoseEquiTotal as DexDose for parity (the LLM-side col)
    src['DexDoseEquiTotal'] = src['DexDose']
    src['MedicalRecordNum'] = src['MedicalRecordNum'].astype(int)
    keep = ['MedicalRecordNum', 'DateOrdered', 'day_since_birth',
            'TodaysWeight', 'VTBI', 'TPNHours', 'LineID_2', 'AANDC',
            'AdultMVIDose', 'PedMVIDose', 'L_Cyst'] + ALL_NUTS
    keep = [c for c in keep if c in src.columns]
    src = src[keep].copy()
    src['DateOrdered'] = pd.to_datetime(src['DateOrdered'], errors='coerce')
    src['_key'] = src['MedicalRecordNum'].astype(str) + '_' + src['DateOrdered'].astype(str)
    return src.set_index('_key', drop=False)


# ----------------------------------------------------------------------
# Tagging
# ----------------------------------------------------------------------
def tag_one(pred, gt, prior, meta, capo_eval):
    """Return dict of 10 boolean tags for one case."""
    tags = {k: False for k in TAG_ORDER}

    # T1 wrong direction (any major nut where yesterday's value was non-trivial
    # AND today's prescription changed by ≥10% AND pred moved the wrong way)
    if prior is not None:
        for n in MAJOR:
            prev = prior.get(n)
            today = gt.get(n)
            p = pred.get(n)
            if (prev is None or today is None or p is None
                or prev <= SAFETY_TOL or today is None):
                continue
            if abs(today - prev) < 0.10 * abs(prev):
                continue  # actual didn't really change
            if (p - prev) * (today - prev) < 0 and abs(p - today) > 0.10 * abs(today):
                tags["wrong_direction"] = True
                break

    # T2 / T3 magnitude
    for n in MAJOR:
        g = gt.get(n); p = pred.get(n)
        if g is None or p is None or g <= SAFETY_TOL:
            continue
        if p > 2.0 * g:
            tags["over_shoot"] = True
        if p < 0.5 * g:
            tags["under_shoot"] = True

    # T4 / T5 omit / add
    for n in ALL_NUTS:
        g = gt.get(n); p = pred.get(n)
        if g is None or p is None:
            continue
        if g > SAFETY_TOL and p <= SAFETY_TOL:
            tags["omitted_component"] = True
        if g <= SAFETY_TOL and p > SAFETY_TOL:
            tags["added_component"] = True

    # T6 stale copy
    if prior is not None:
        any_actual_changed = False
        all_pred_match_prior = True
        for n in MAJOR:
            prev = prior.get(n); g = gt.get(n); p = pred.get(n)
            if prev is None or g is None or p is None:
                continue
            denom = max(abs(prev), 1e-3)
            if abs(g - prev) / denom > 0.10:
                any_actual_changed = True
            if abs(p - prev) / denom > 0.05:
                all_pred_match_prior = False
        tags["stale_copy"] = any_actual_changed and all_pred_match_prior

    # T7 safety: build a row that compute_compliance helpers expect
    row = dict(meta)
    for n in ALL_NUTS:
        row[n] = pred.get(n, 0) or 0
    row['DexDose'] = row.get('DexDoseEquiTotal', 0)
    try:
        cl_ok = cal_chloride(row) >= 0
    except Exception:
        cl_ok = True
    try:
        osm = get_osm(row)
        peri = (meta.get('LineID_2') == 1)
        osm_ok = (not peri) or (osm < 950)
    except Exception:
        osm_ok = True
    try:
        aa_ok = get_AACompliance(row)
        aa_ok = True if pd.isna(aa_ok) else bool(aa_ok)
    except Exception:
        aa_ok = True
    # Dex ceiling
    dex = row.get('DexDoseEquiTotal', 0) or 0
    peri = (meta.get('LineID_2') == 1)
    dex_ok = (dex <= 12.5) if peri else (dex <= 30)
    # Ca ceiling
    ca_conc = row['Calcium'] * (meta.get('TodaysWeight') or 1) / max(meta.get('VTBI') or 1, 1e-3)
    ca_ok = (ca_conc <= 3.05) if peri else (ca_conc <= 8)
    # K ceiling
    k_conc = row['Potassium'] * (meta.get('TodaysWeight') or 1) / max((meta.get('VTBI') or 1) / 1000, 1e-3)
    k_ok = (k_conc <= 60) if peri else (k_conc <= 120)
    # Ca-PO4
    capo_ok = True
    try:
        if capo_eval is not None and (row['AADose'] > 0) and (meta.get('TodaysWeight')
                                                             and meta.get('VTBI')):
            wt = meta['TodaysWeight']; vol = meta['VTBI']
            sub = pd.DataFrame({
                'aa':  [row['AADose']    * wt / vol * 100],
                'dex': [row.get('DexDoseEquiTotal', 0)],
                'ca':  [Ca_mg_to_Eq(row['Calcium']) * wt / (vol / 1000)],
                'po4': [row['Phosphate'] * wt / vol * 1000],
                'cys': [bool(meta.get('L_Cyst', 0))],
            })
            res = capo_eval.evaluate_capo4_curve_position(
                sub, aa_col='aa', dex_col='dex', ca_col='ca', po4_col='po4', cys_col='cys')
            left = res['capo4_left_of_curve'].iloc[0]
            seg = res['capo4_segment_found'].iloc[0]
            if seg and (left is False):
                capo_ok = False
    except Exception:
        capo_ok = True
    tags["safety_violation"] = not all([cl_ok, osm_ok, aa_ok, dex_ok, ca_ok, k_ok, capo_ok])

    # T8 early DOL
    dol = meta.get('day_since_birth')
    if dol is not None and not pd.isna(dol):
        tags["early_dol"] = (dol <= 3)

    # T9 no prior
    tags["no_prior_order"] = (prior is None)

    # T10 GIR out of range
    gir = pred.get('GIR')
    if gir is not None:
        tags["gir_out_of_range"] = (gir < 4) or (gir > 14)

    # T11 Round-number bias: ≥5 of 7 major nutrients have predicted values
    # that round to .0 or .5 (modulo numerical noise).
    round_count = 0
    for n in MAJOR:
        p = pred.get(n)
        if p is None or p <= SAFETY_TOL:
            continue
        frac = p - int(p)
        if abs(frac) < 0.005 or abs(frac - 0.5) < 0.005:
            round_count += 1
    tags["round_number_bias"] = (round_count >= 5)

    # T12 Hit a textbook validation max exactly while actual is below
    # (uses published Lucile Packard / Epic template hard limits)
    MAX_RULES = [
        ('AADose',           4.0),
        ('FatDose',          3.5),
        ('FatDose',          3.0),
        ('DexDoseEquiTotal', 12.5),
        ('DexDoseEquiTotal', 30.0),
        ('Sodium',           9.9),
        ('Potassium',        7.0),
    ]
    clipped = False
    for n, max_val in MAX_RULES:
        p = pred.get(n); g = gt.get(n)
        if p is None or g is None:
            continue
        if abs(p - max_val) < 0.05 and (g + 0.05 < max_val):
            clipped = True
            break
    tags["max_value_clipped"] = clipped

    # T13 Canonical starting-dose cluster: ≥3 of these textbook starters hit exactly
    CANONICAL = {
        'AADose':           [3.0],
        'FatDose':          [1.0, 2.0, 3.0],
        'DexDoseEquiTotal': [12.5],
        'Sodium':           [3.0],
        'Potassium':        [2.0],
        'Calcium':          [300.0, 400.0, 500.0],
        'Magnesium':        [0.3],
    }
    hits = 0
    for n, vals in CANONICAL.items():
        p = pred.get(n)
        if p is None:
            continue
        if any(abs(p - v) < 0.05 for v in vals):
            hits += 1
    tags["canonical_starting_dose"] = (hits >= 3)

    # T14 Exact prior copy: ≥4 of 7 major nutrients exactly equal yesterday's value
    if prior is not None:
        exact_copies = 0
        for n in MAJOR:
            prev = prior.get(n); p = pred.get(n)
            if prev is None or p is None:
                continue
            if abs(p - prev) < 0.005:
                exact_copies += 1
        tags["exact_prior_copy"] = (exact_copies >= 4)

    # T15 Phosphate predicted exactly 0
    phos = pred.get('Phosphate')
    if phos is not None:
        tags["predicted_phos_zero"] = (phos <= SAFETY_TOL)

    # T16 MVI = textbook fixed dose
    mvi = pred.get('MVITotal')
    if mvi is not None:
        tags["default_mvi"] = any(abs(mvi - v) < 0.05 for v in [2.0, 5.0, 10.0])

    return tags


def case_to_dict(row, suffix='_pred'):
    """Pull a model's prediction (or _gt for actual) into a {nutrient: value} dict."""
    d = {}
    for n in ALL_NUTS + ['GIR']:
        col = f'{n}{suffix}'
        if col in row.index:
            d[n] = row[col]
    return d


def main():
    print("Loading detailed CSVs...")
    gpt = pd.read_csv(GPT_DETAIL)
    tpn = pd.read_csv(TPN_DETAIL)
    gpt['mrn'] = gpt['mrn'].astype(int)
    tpn['mrn'] = tpn['mrn'].astype(int)

    print(f"GPT-5.4 rows: {len(gpt)}, TPN2.0 rows: {len(tpn)}")
    src = build_prior_lookup(SOURCE)

    print("Loading Ca-PO4 evaluator...")
    capo_evaluator = load_capo_evaluator()

    # Build (mrn -> sorted DateOrdered list) so we can find "yesterday"
    src_sorted = src.sort_values(['MedicalRecordNum', 'DateOrdered'])

    print(f"Building per-mrn timelines...")
    timelines = {mrn: g for mrn, g in src_sorted.groupby('MedicalRecordNum')}

    # Ground-truth file maps index -> (mrn, date_ordered) for lookup
    gt_records = json.load(open(GT_JSON))
    idx_to_date = {r['index']: r['date_ordered'] for r in gt_records}

    def prior_meta(mrn, idx):
        """Return (prior_prescription_dict, meta_for_today) or (None, meta)."""
        if mrn not in timelines:
            return None, {}
        tl = timelines[mrn]
        date_str = idx_to_date.get(idx)
        if date_str is None:
            return None, {}
        date = pd.to_datetime(date_str, errors='coerce')
        if pd.isna(date):
            return None, {}
        today_row = tl[tl.DateOrdered == date]
        if today_row.empty:
            return None, {}
        today = today_row.iloc[0]
        prior_rows = tl[tl.DateOrdered < date].tail(1)
        prior_dict = None
        if not prior_rows.empty:
            pr = prior_rows.iloc[0]
            prior_dict = {n: pr.get(n, 0) for n in ALL_NUTS}
        meta = {
            'day_since_birth': today.get('day_since_birth'),
            'TodaysWeight':    today.get('TodaysWeight'),
            'VTBI':            today.get('VTBI'),
            'TPNHours':        today.get('TPNHours', 24),
            'LineID_2':        today.get('LineID_2'),
            'AANDC':           today.get('AANDC', ''),
            'AdultMVIDose':    today.get('AdultMVIDose', 0),
            'PedMVIDose':      today.get('PedMVIDose', 0),
            'L_Cyst':          today.get('L_Cyst', 0),
        }
        return prior_dict, meta

    # Tag every case
    out_rows = []
    for i, row in gpt.iterrows():
        idx = int(row['index'])
        mrn = int(row['mrn'])
        prior, meta = prior_meta(mrn, idx)
        gt_dict = case_to_dict(row, '_gt')
        gpt_pred = case_to_dict(row, '_pred')

        # Find matching TPN2.0 row by index
        tpn_row = tpn[tpn['index'] == idx]
        tpn_pred = case_to_dict(tpn_row.iloc[0], '_pred') if not tpn_row.empty else None

        tg = tag_one(gpt_pred, gt_dict, prior, meta, capo_evaluator)
        tg_tpn = tag_one(tpn_pred, gt_dict, prior, meta, capo_evaluator) if tpn_pred else {k: None for k in TAG_ORDER}

        out_rows.append({
            'index': idx, 'mrn': mrn, 'rx_day': int(row.get('rx_day', -1)),
            **{f'gpt54_{k}': v for k, v in tg.items()},
            **{f'tpn2_{k}': v for k, v in tg_tpn.items()},
        })

        if (i + 1) % 100 == 0:
            print(f"  tagged {i + 1}/{len(gpt)}")

    out_df = pd.DataFrame(out_rows)
    out_df.to_csv(OUT_PER_CASE, index=False)
    print(f"\nSaved per-case tags: {OUT_PER_CASE}")

    # ---- Summary + Wilcoxon ----------------------------------------------
    summary = []
    for tag in TAG_ORDER:
        g_col = f'gpt54_{tag}'; t_col = f'tpn2_{tag}'
        gv = out_df[g_col].astype(float)
        tv = out_df[t_col].astype(float).fillna(0)
        try:
            stat, p = wilcoxon(gv, tv, zero_method='wilcox', alternative='two-sided')
        except ValueError:
            stat, p = float('nan'), float('nan')
        summary.append({
            'tag': tag,
            'tag_label': TAG_LABELS[tag].replace('\n', ' '),
            'gpt54_prevalence': float(gv.mean()),
            'tpn2_prevalence':  float(tv.mean()),
            'delta_pp':         float((gv.mean() - tv.mean()) * 100),
            'wilcoxon_p':       float(p),
        })

    sdf = pd.DataFrame(summary)
    sdf.to_csv(OUT_SUMMARY, index=False)
    print(f"Saved summary: {OUT_SUMMARY}")
    print("\n" + sdf.to_string(index=False))

    # ---- Plot ------------------------------------------------------------
    LABEL_SIZE = 22
    TICK_SIZE = 15

    fig, ax = plt.subplots(figsize=(16, 7))
    y = np.arange(len(TAG_ORDER))
    bar_h = 0.36
    for j, (key, color, lbl) in enumerate([
        ('gpt54_prevalence', '#bbbbbb', 'GPT-5.4 (zero-shot)'),
        ('tpn2_prevalence',  '#3498db', 'TPN2.0'),
    ]):
        vals = 100 * sdf[key].values
        offset = (j - 0.5) * bar_h
        ax.barh(y + offset, vals, bar_h, color=color,
                edgecolor='black', linewidth=1.2, label=lbl)
        for yi, v in zip(y + offset, vals):
            ax.text(v + 0.6, yi, f"{v:.1f}%", va='center', fontsize=TICK_SIZE - 2)

    # Sig stars
    for yi, p, dpp in zip(y, sdf['wilcoxon_p'].values, sdf['delta_pp'].values):
        if pd.isna(p):
            continue
        stars = '****' if p < 1e-4 else ('***' if p < 1e-3 else ('**' if p < 1e-2 else ('*' if p < 5e-2 else '')))
        if stars:
            xpos = max(100 * sdf['gpt54_prevalence'].iloc[yi],
                       100 * sdf['tpn2_prevalence'].iloc[yi]) + 8
            ax.text(xpos, yi, stars, ha='left', va='center',
                    fontsize=TICK_SIZE, fontweight='bold')

    ax.set_yticks(y)
    ax.set_yticklabels([TAG_LABELS[t] for t in TAG_ORDER], fontsize=TICK_SIZE)
    ax.invert_yaxis()
    ax.set_xlabel("Cases with tag (%)", fontsize=LABEL_SIZE)
    ax.tick_params(axis='x', labelsize=TICK_SIZE)
    ax.set_xlim(0, 100)
    ax.grid(True, alpha=0.3, axis='x')
    ax.set_axisbelow(True)
    for sp in ['top', 'right']:
        ax.spines[sp].set_visible(False)
    ax.legend(loc='lower right', fontsize=TICK_SIZE, frameon=False)

    plt.tight_layout()
    plt.savefig(OUT_PLOT, dpi=500, bbox_inches='tight')
    print(f"\nSaved plot: {OUT_PLOT}")


if __name__ == "__main__":
    main()
