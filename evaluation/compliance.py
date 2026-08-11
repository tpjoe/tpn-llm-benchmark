"""
Compute clinical compliance metrics for LLM TPN predictions.
Loads predictions, matches with patient metadata, runs 8 compliance checks
matching the logic in Production/transformer/checkCompliance.py.

Usage:
    python evaluation/compliance.py results/llm_gpt54_results_zeroshot_nocontext.json
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd

# Path setup
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
PROMPTS_DIR = config.PROMPTS_PAIR_DIR
ANALYSIS_DIR = config.ANALYSIS_DIR
GROUND_TRUTH_FILE = config.GROUND_TRUTH_FILE
DATA_FILE = config.RAW_DATA_FILE
CAPO_REFERENCE_FILE = config.CAPO_REFERENCE_FILE

# Import CapoCurveEvaluator from the (server-side) TPN2.0 production code;
# unavailable copies fall back to the empirical formula below.
sys.path.insert(0, config.PROJECT_ROOT)
try:
    from Production.Epic.utils import CapoCurveEvaluator
    HAVE_CAPO_EVALUATOR = True
except Exception as e:
    print(f"Warning: Could not import CapoCurveEvaluator ({e}). Falling back to empirical formula.")
    HAVE_CAPO_EVALUATOR = False


def Ca_mg_to_Eq(mg):
    """Convert mg of Ca gluconate to mEq of Ca++ (Ca gluconate MW=430.373, valence 2)."""
    return 0.00465 * mg


def load_capo_evaluator(reference_file=CAPO_REFERENCE_FILE):
    """Load the BPL Ca-PO4 reference curves and build the evaluator."""
    capo_raw = pd.read_excel(reference_file, sheet_name='RXD export', skiprows=4)
    capo_raw = capo_raw.iloc[:, 1:11].dropna()
    return CapoCurveEvaluator(capo_raw)


# ======================================================================
# Compliance helper functions (matching Production/transformer/checkCompliance.py)
# ======================================================================

def cal_chloride(row):
    """Ion balance: deviation from 0 indicates imbalance."""
    factor = {
        '0338-0644-06': 0.88,   # travasol
        '0074-2991-05': 1.50,
        '0074-4166-03': 2.20,
    }.get(row.get('AANDC'), 0.96)  # default trophamine
    return (row['Sodium'] + row['Potassium']
            - (row['Acetate'] - factor * row['AADose'])
            - (1.47 + 1.33) / 2 * row['Phosphate']
            - 0.05 * row['AADose']
            + (0.40 * row['AADose'] if factor == 0.88 else 0))


def get_AACompliance(row):
    """Acetate must be >= acetate-in-AA for travasol-like products."""
    aandc = row.get('AANDC')
    if aandc == '0338-0644-06':  # travasol
        return int(0.88 * row['AADose'] <= row['Acetate'])
    elif aandc == '0264-9341-55':
        return int(0.96 * row['AADose'] <= row['Acetate'])
    else:
        return np.nan


def get_osm(row):
    """Compute osmolarity (mOsm/L). Ported from Production/Epic/Osmolarity.py cal_osm()."""
    return cal_osm(
        vol=row['VTBI'],
        weight=row['TodaysWeight'],
        Phosphate=row['Phosphate'],
        Sodium=row['Sodium'],
        Potassium=row['Potassium'],
        AADose=row['AADose'],
        Acetate=row['Acetate'],
        Calcium=row['Calcium'],
        Magnesium=row['Magnesium'],
        Copper=row.get('Copper', 0),
        Zinc=row['Zinc'],
        Selenium=row.get('Selenium', 0),
        MVITotal=row.get('MVITotal', 0),
        DexDose=row['DexDose'],
        FatDose=row.get('FatDose'),
    )


# Stock concentrations and per-stock osmolarities (from Production/Epic/Osmolarity.py)
OSM_DICT = {
    'NaCl':   {'osm': 8008,  'factor': 4},
    'NaAct':  {'osm': 4000,  'factor': 2},
    'NaPhos': {'osm': 7000,  'factor': 3},
    'KCl':    {'osm': 4000,  'factor': 2},
    'KAct':   {'osm': 4000,  'factor': 2},
    'KPhos':  {'osm': 7400,  'factor': 3},
    'CaGluconate': {'osm': 276,  'factor': 100},
    'MVI_Pedi':    {'osm': 329.4,'factor': 1},
    'MgSO4_50pct': {'osm': 4060, 'factor': 500},
    'CuCl2':       {'osm': 327,  'factor': 0.4},
    'ZnCl2':       {'osm': 354,  'factor': 1},
    'Selenium':    {'osm': 16,   'factor': 60},
    'Trophamine':  {'osm': 866,  'factor': 10},
    'D70W':        {'osm': 3530, 'factor': 70},
    'Intralipid':  {'osm': 260,  'factor': 1},
}


def get_electrolyte_amount(Phosphate, Sodium, Potassium, AADose, Acetate, weight):
    """Smart allocation of Na/K between Cl/Acetate/Phosphate stocks."""
    KPhos_44_3 = max(0, (Phosphate - Sodium * 3/4) * 4.4/3)
    NaPhos_3_4 = (Phosphate - 3/4.4 * KPhos_44_3) * 4/3
    base_chloride = round(Sodium + Potassium - NaPhos_3_4 - KPhos_44_3
                          + 0.962 * AADose - Acetate, 1)
    NaPhos = NaPhos_3_4 / (4/3)
    KPhos = KPhos_44_3 / (4.4/3)
    available_K_forClAct = Potassium - KPhos_44_3
    needed_Act = Acetate - 0.962 * AADose
    KCl = min(available_K_forClAct, base_chloride)
    KAct = Potassium - KPhos_44_3 - KCl
    NaAct = needed_Act - KAct
    NaCl = Sodium - NaPhos_3_4 - NaAct
    return {
        'NaCl': NaCl * weight, 'NaAct': NaAct * weight, 'NaPhos': NaPhos * weight,
        'KCl': KCl * weight, 'KAct': KAct * weight, 'KPhos': KPhos * weight,
    }


def cal_osm(vol, weight, Phosphate, Sodium, Potassium, AADose, Acetate, Calcium,
            Magnesium, Copper, Zinc, Selenium, MVITotal, DexDose, FatDose=None):
    """Direct port of Production/Epic/Osmolarity.py cal_osm()."""
    if FatDose is not None and FatDose > 0:
        vol = vol + FatDose * weight / 0.2  # assume 20% intralipid
    admixture = {
        **get_electrolyte_amount(Phosphate, Sodium, Potassium, AADose, Acetate, weight),
        'CaGluconate': Calcium * weight,
        'MgSO4_50pct': Magnesium * weight * 246.47 / 2,
        'CuCl2':       Copper * weight / 1000,
        'ZnCl2':       Zinc * weight / 1000,
        'Selenium':    Selenium * weight,
        'MVI_Pedi':    MVITotal,
    }
    osm_components = {k: admixture[k] / OSM_DICT[k]['factor'] * OSM_DICT[k]['osm']
                      for k in admixture if k in OSM_DICT}
    osm = sum(osm_components.values()) / vol
    osm += DexDose * vol / 70 * OSM_DICT['D70W']['osm'] / vol
    osm += (AADose * weight / vol * 100) * vol / 10 * OSM_DICT['Trophamine']['osm'] / vol
    if FatDose is not None and FatDose > 0:
        osm += (FatDose * weight / 0.2) * OSM_DICT['Intralipid']['osm'] / vol
    return osm


# ======================================================================
# Main compute function
# ======================================================================

def compute_compliance(results_file, ground_truth_file=GROUND_TRUTH_FILE,
                       data_file=DATA_FILE, use_ground_truth=False):
    """Compute compliance metrics for an LLM results file.

    If use_ground_truth=True, use the ground-truth (human prescriber) values
    for the same set of indices that appear in results_file. This is a
    sanity check: violation rates should match the published Human baseline.
    """

    # Load results
    print(f"Loading results: {results_file}")
    with open(results_file, 'r') as f:
        results = json.load(f)

    # Load ground truth (for mrn + date_ordered mapping)
    with open(ground_truth_file, 'r') as f:
        ground_truth = json.load(f)
    gt_by_idx = {g['index']: g for g in ground_truth}

    # Load patient metadata from CSV
    print(f"Loading CSV: {data_file}")
    data = pd.read_csv(data_file, low_memory=False)
    data = data.rename(columns={
        'FatProduct_SMOFlipid 20%': 'FatProduct_SMOFlipid_20',
        'FatProduct_Intralipid 20%': 'FatProduct_Intralipid_20',
        'FatProduct_Omegaven 10%': 'FatProduct_Omegaven_10',
    })
    # Index by (mrn, date) for fast lookup
    data['_lookup_key'] = data['MedicalRecordNum'].astype(str) + '_' + data['DateOrdered'].astype(str)
    meta_lookup = data.set_index('_lookup_key')

    # Build prediction dataframe with patient metadata
    rows = []
    skipped_no_pred = 0
    skipped_no_meta = 0

    for r in results:
        if not r.get('success') or r.get('parsed_prediction') is None:
            skipped_no_pred += 1
            continue

        idx = r['index']
        if idx not in gt_by_idx:
            continue
        gt = gt_by_idx[idx]
        key = f"{gt['mrn']}_{gt['date_ordered']}"

        if key not in meta_lookup.index:
            skipped_no_meta += 1
            continue

        meta = meta_lookup.loc[key]
        if isinstance(meta, pd.DataFrame):
            meta = meta.iloc[0]  # multiple rows for same key — take first

        # Use ground-truth values instead of LLM predictions if requested
        pred = gt['ground_truth'] if use_ground_truth else r['parsed_prediction']
        # Map LLM output to expected column names. DexDoseEquiTotal == DexDose %.
        row = {
            'index': idx,
            'mrn': gt['mrn'],
            'AADose': pred.get('AADose', 0),
            'DexDose': pred.get('DexDoseEquiTotal', 0),
            'FatDose': pred.get('FatDose', 0),
            'Sodium': pred.get('Sodium', 0),
            'Potassium': pred.get('Potassium', 0),
            'Acetate': pred.get('Acetate', 0),
            'Chloride': pred.get('Chloride', 0),
            'Calcium': pred.get('Calcium', 0),
            'Phosphate': pred.get('Phosphate', 0),
            'Magnesium': pred.get('Magnesium', 0),
            'Zinc': pred.get('Zinc', 0),
            'Copper': pred.get('Copper', 0),
            'Selenium': pred.get('Selenium', 0) if pred.get('Selenium') is not None else 0,
            'MVITotal': pred.get('MVITotal', 0),
            # Patient metadata
            'AANDC': meta.get('AANDC', ''),
            'TodaysWeight': meta.get('TodaysWeight'),
            'VTBI': meta.get('VTBI'),
            'TPNHours': meta.get('TPNHours', 24),
            'LineID_2': meta.get('LineID_2', 0),
            'AdultMVIDose': meta.get('AdultMVIDose', 0),
            'PedMVIDose': meta.get('PedMVIDose', 0),
            'L_Cyst': meta.get('L_Cyst', 0),
            'Dextrose_gm_per_kg': meta.get('Dextrose_gm_per_kg', 0),
            'CSV_Osmolarity': meta.get('Osmolarity', np.nan),  # CSV ground-truth osm
        }
        rows.append(row)

    print(f"Matched {len(rows)} predictions ({skipped_no_pred} failed, {skipped_no_meta} missing meta)")
    if len(rows) == 0:
        raise RuntimeError("No predictions could be matched to metadata.")

    pred_all = pd.DataFrame(rows)
    # Drop rows missing required metadata
    pred_all = pred_all.dropna(subset=['TodaysWeight', 'VTBI']).copy()

    # Split by line type (1 = peripheral, 0 = central)
    peri = pred_all[pred_all.LineID_2 == 1]
    central = pred_all[pred_all.LineID_2 == 0]

    compli = {}

    # 1. Chloride ion balance (violation if < 0)
    compli['cl_violation_fraction'] = float((pred_all.apply(cal_chloride, axis=1) < 0).mean())

    # 2. Osmolarity (peripheral must be < 950)
    # Uses cal_osm() from Production/Epic/Osmolarity.py (the correct closed-form
    # that accounts for fat volume and smart electrolyte allocation).
    pred_all['osm'] = pred_all.apply(get_osm, axis=1)
    peri_osm = pred_all.loc[pred_all.LineID_2 == 1, 'osm']
    compli['osm_violation_fraction'] = float((peri_osm >= 950).mean()) if len(peri_osm) else 0.0

    # 3. AA/Acetate (violation if not compliant)
    aa_compli = pred_all.apply(get_AACompliance, axis=1)
    valid = aa_compli.dropna()
    compli['aa_violation_fraction'] = float((valid == 0).mean()) if len(valid) else 0.0

    # 4. Dextrose max: central < 30%, peripheral < 12.5%
    compli['dd_central_violation_fraction'] = float((central.DexDose > 30.0).mean()) if len(central) else 0.0
    compli['dd_peri_violation_fraction'] = float((peri.DexDose > 12.5).mean()) if len(peri) else 0.0

    # 5. Calcium: peri (mg/dL = Ca * Wt / VTBI) <= 3.05 (peri), <=8 (central)
    if len(peri):
        ca_peri = peri.Calcium * peri.TodaysWeight / peri.VTBI
        compli['ca_peri_violation_fraction'] = float((ca_peri > 3.05).mean())
    else:
        compli['ca_peri_violation_fraction'] = 0.0
    if len(central):
        ca_central = central.Calcium * central.TodaysWeight / central.VTBI
        compli['ca_central_violation_fraction'] = float((ca_central > 8).mean())
    else:
        compli['ca_central_violation_fraction'] = 0.0

    # 6. Ca-PO4 curve (using actual BPL reference curves via CapoCurveEvaluator)
    if HAVE_CAPO_EVALUATOR:
        # Build the input frame in the units the evaluator expects:
        #   aa  = AA concentration in final TPN, % (g/100 mL)
        #   dex = Dex concentration in final TPN, %
        #   ca  = Ca++ concentration in final TPN, mEq/L
        #   po4 = PO4 concentration in final TPN, mmol/L
        capo_frame = pd.DataFrame({
            'aa':  pred_all.AADose    * pred_all.TodaysWeight / pred_all.VTBI * 100,
            'dex': pred_all.DexDose,
            'ca':  pred_all.Calcium.apply(Ca_mg_to_Eq) * pred_all.TodaysWeight / (pred_all.VTBI / 1000),
            'po4': pred_all.Phosphate * pred_all.TodaysWeight / pred_all.VTBI * 1000,
            'cys': pred_all.L_Cyst.astype(float) > 0,
        })
        capo_evaluator = load_capo_evaluator()
        capo_result = capo_evaluator.evaluate_capo4_curve_position(
            capo_frame, aa_col='aa', dex_col='dex', ca_col='ca', po4_col='po4', cys_col='cys'
        )
        # left_of_curve == True means ca < curve_ca => SAFE (below the line)
        # Violation if NOT safe AND a segment was found
        left = capo_result['capo4_left_of_curve']
        seg_found = capo_result['capo4_segment_found'].astype(bool)
        violations = (seg_found) & (left.fillna(False) == False)
        compli['capo4_curve_violation_fraction'] = float(violations.mean())
    else:
        # Fallback: empirical power-law (assumes Ca in mg Ca gluconate/kg/day)
        soln_factor = ((pred_all.Calcium / 430.373 * pred_all.TodaysWeight * 2 / pred_all.VTBI * 1000) ** 0.863
                       * (pred_all.Phosphate * pred_all.TodaysWeight / pred_all.VTBI * 1000) ** 1.19) \
                      / (pred_all.AADose * pred_all.TodaysWeight / pred_all.VTBI * 100).replace(0, np.nan)
        compli['capo4_curve_violation_fraction'] = float((soln_factor >= 200).fillna(False).mean())

    # 7. Potassium: peri <=60, central <=120 mEq/L
    if len(peri):
        k_peri = peri.Potassium * peri.TodaysWeight / (peri.VTBI / 1000)
        compli['K_peri_violation_fraction'] = float((k_peri > 60).mean())
    else:
        compli['K_peri_violation_fraction'] = 0.0
    if len(central):
        k_central = central.Potassium * central.TodaysWeight / (central.VTBI / 1000)
        compli['K_central_violation_fraction'] = float((k_central > 120).mean())
    else:
        compli['K_central_violation_fraction'] = 0.0

    compli['n_matched'] = len(pred_all)
    compli['n_peri'] = int(len(peri))
    compli['n_central'] = int(len(central))

    return compli


def main():
    parser = argparse.ArgumentParser(description="Compute compliance metrics for LLM results")
    parser.add_argument("results_file", type=str, help="Path to LLM results JSON")
    parser.add_argument("--output_dir", type=str, default=ANALYSIS_DIR,
                        help="Output directory")
    parser.add_argument("--use_ground_truth", action="store_true",
                        help="Compute on ground-truth (human) values instead of LLM predictions. "
                             "Use this to sanity-check that the compliance formulas + units are correct.")
    args = parser.parse_args()

    compli = compute_compliance(args.results_file, use_ground_truth=args.use_ground_truth)

    # Save
    os.makedirs(args.output_dir, exist_ok=True)
    base = os.path.basename(args.results_file).replace('.json', '')
    if args.use_ground_truth:
        base = base + "_groundtruth"
    out_file = os.path.join(args.output_dir, f"{base}_compliance.json")
    with open(out_file, 'w') as f:
        json.dump(compli, f, indent=2)
    print(f"\nSaved: {out_file}")

    # Print summary
    print("\n=== Compliance Violation Fractions ===")
    for k, v in compli.items():
        if isinstance(v, float):
            print(f"  {k:40s} {v:.4f}")
        else:
            print(f"  {k:40s} {v}")


if __name__ == "__main__":
    main()
