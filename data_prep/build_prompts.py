import os
import pandas as pd
import numpy as np

# Set up paths (same as main_work_PreProduction.py)
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
os.makedirs(config.WORK_DIR, exist_ok=True)
os.chdir(config.WORK_DIR)

# Load TPN data (same as main_work_PreProduction.py)
data = pd.read_csv(config.RAW_DATA_FILE)
data_ori = pd.read_csv(config.RAW_ORDERS_FILE, low_memory=False).iloc[:, 1:]
data_ori = data_ori.drop_duplicates(['MedicalRecordNum', 'OrderNum'], keep='last')                                                                                                                                                                                    
                                                                                                                                                                   
input_var = ["gest_age", "bw",# 'RxDay',
            'gender_concept_id_8507', 'gender_concept_id_8532',  #<<<<<<<<<<<<< proccess it 'gender_concept_id_0',
            'race_concept_id_8515', 'race_concept_id_8516',  #'race_concept_id_0',
            'race_concept_id_8527', 'race_concept_id_8557', 'race_concept_id_8657',
            # 'RxDayShifted', 'shiftedBy',

            'Alb_lab_value', 'Ca_lab_value', 'Cl_lab_value', 'CO2_lab_value',
            'Glu_lab_value', 'K_lab_value', 'Mg_lab_value', 'Na_lab_value',
            'PO4_lab_value', 'BUN_lab_value', 'Cr_lab_value', 'Tri_lab_value',
            'ALKP_lab_value', 'ALT_lab_value', 'AST_lab_value', 'CaI_lab_value',
            "TodaysWeight", "day_since_birth", "max_chole_TPNEHR",

            "FluidDose", "EnteralTotalDose", "Enteral_kcal_per_kg",
            # "VnFTBI",
            "TPNDose",
            "TPNHours",
            # "InfusionRate",
            # "FatInfusionRate",
            "ProtocolName_NEONATAL", # "ProtocolName_PEDIATRIC",
            "LineID_2", #"LineID_1",
            'FatProduct_SMOFlipid_20', 'FatProduct_Intralipid_20', 'FatProduct_Omegaven_10'#, "TPNDose"
            ]

vars_3 = ['FatDose', 'AADose', 'DexDoseEquiTotal', 'Acetate', 'Calcium', 'Copper', 'Famotidine', #'Heparin',
          'Levocar', 'Magnesium', 'MVITotal', 'Phosphate', 'Potassium', 'Selenium', 'Sodium', 'Zinc', 'GIR', 'Chloride']

# Identify lab columns to create fresh indicators (same as main_work_PreProduction.py)
_temp_lab_cols = [col for col in input_var if 'lab_value' in col]
_fresh_cols = ['fresh_' + col for col in _temp_lab_cols]
lab_cols_ori = [i.replace('_lab_value', 'ObsValue') for i in _temp_lab_cols]

# Merge with original data to get freshness indicators
data = data.merge(data_ori[['MedicalRecordNum', 'OrderNum'] + lab_cols_ori], on=['MedicalRecordNum', 'OrderNum'])
data[_fresh_cols] = (~data[lab_cols_ori].isna()).astype(float)

data = data.rename(columns={'FatProduct_SMOFlipid 20%': 'FatProduct_SMOFlipid_20', 
                                    'FatProduct_Intralipid 20%': 'FatProduct_Intralipid_20', 
                                    'FatProduct_Omegaven 10%': 'FatProduct_Omegaven_10'})
data['MVIDose'] = data.PedMVIDose + data.AdultMVIDose
data['MVITotal'] = data['MVIDose'] * data['TodaysWeight']
data['VnFTBI'] = data['VTBI'] + data['FatVolume']
data['Famotidine'] = data['Famotidine'] + data['Ranitidine']/3.75

# data['Chloride'] = data.apply(cal_chloride, axis=1)
data['Chloride'] = data.Cl_Act_Ratio * data.Acetate
data['Chloride'] = data['Chloride'] + (data.Tot_NNL_IV_Na/data.TodaysWeight).values
data['DexDoseEquiTotal'] = (data.DexDose/100*(data.VTBI) + data.NNL_Dextrose/1000)/(data.VTBI)*100 #if we were to include all dexdose, but using only TPNVol, not NNL volume
data['Dose_NNL_IV_Dex'] = data['DexDoseEquiTotal'] - data['DexDose']
data[['Dose_NNL_IV_Na', 'Dose_NNL_IV_Cl', 'Dose_NNL_IV_Act']] = data[['Tot_NNL_IV_Na', 'Tot_NNL_IV_Na', 'Tot_NNL_IV_Act']].div(data['TodaysWeight'], axis=0).values
data['Dose_NNL_IV_K'] = 0
data['Dose_NNL_IV_Cl'] = data['Dose_NNL_IV_Na'] + data['Dose_NNL_IV_K'] - data['Dose_NNL_IV_Act']
data['AANDC_code'] = data.AANDC.apply(lambda x: 0 if x=='0338-0644-06' else 1 if x=='0074-2991-05' else 2 if x=='0074-4166-03' else 3)
data['IVVol'] = data.VTBI + data.apply(lambda x: x['FatDose'] * x['TodaysWeight']/0.1 if x['FatProduct_Omegaven_10']==1 else \
                                                 x['FatDose'] * x['TodaysWeight']/0.2, axis=1) # data['FluidDose'] = data['IVVol'] + data['EnteralTotal']
data['GIR'] = data.InfusionRate * data.DexDose * 10/(data.TodaysWeight * 60)/1.1
data['Selenium'] = data.Selenium.apply(lambda x: 3 if x<=3 else x)
data['GIRTotal'] = data['GIR'] + data['NonPN_DexMgPerKgPerMin']
data['TPNDose'] = data['VnFTBI'] / data['TodaysWeight']
data['EnteralTotalDose'] = data['EnteralTotal']/data.TodaysWeight

# Keep both filtered and unfiltered versions
data_all = data.copy()
data = data.loc[data.ProtocolName_NEONATAL==1, :]  # Filtered for batch mode
# =============================================================================
# Import prompt generation utilities (reload-friendly)
# =============================================================================
import importlib
import prompt_utils as utils

def reload_utils():
    """Reload utils without reloading data."""
    global utils
    utils = importlib.reload(utils)
    print("utils reloaded.")

reload_utils()

# =============================================================================
# Main execution with argparse
# =============================================================================
import argparse

def generate_batch_prompts(data, output_dir, n_samples=5000, max_history=7, random_state=42):
    """Generate prompts for batch of sampled patients (1 day per patient)."""
    os.makedirs(output_dir, exist_ok=True)

    sampled_mrns = data['MedicalRecordNum'].drop_duplicates().sample(n_samples, random_state=random_state)
    sampled_data = data[data['MedicalRecordNum'].isin(sampled_mrns)]

    # Reasoning prompts
    all_prompts_reasoning = utils.generate_prompts_for_dataset(
        sampled_data, max_history=max_history, prompt_type='reasoning',
        one_per_patient=True, random_state=random_state
    )
    utils.export_prompts_for_llm(all_prompts_reasoning, output_dir=output_dir,
                                  filename_prefix="llm_prompts_reasoning", export_ground_truth=True)

    # Simple prompts
    all_prompts_simple = utils.generate_prompts_for_dataset(
        sampled_data, max_history=max_history, prompt_type='simple',
        one_per_patient=True, random_state=random_state
    )
    utils.export_prompts_for_llm(all_prompts_simple, output_dir=output_dir,
                                  filename_prefix="llm_prompts_simple", export_ground_truth=False)

    # Rename ground truth to shared name
    os.rename(f"{output_dir}/llm_prompts_reasoning_ground_truth.json",
              f"{output_dir}/llm_ground_truth.json")
    print("Renamed ground truth to llm_ground_truth.json")


def generate_anonymized_batch_prompts(data, output_dir, n_samples=1000, n_anon=100,
                                       max_history=7, random_state=42, prompt_type='both'):
    """Generate prompts for an anonymized subset of patients.

    Per-patient anonymization:
    - bw: += uniform(-0.2, 0.2)
    - gest_age: += randint(-7, 7)
    - gender: randomly swap
    """
    os.makedirs(output_dir, exist_ok=True)

    # Draw the same patient pool as batch mode
    sampled_mrns = data['MedicalRecordNum'].drop_duplicates().sample(n_samples, random_state=random_state)

    # Sub-sample n_anon patients
    anon_mrns = sampled_mrns.sample(n_anon, random_state=random_state)
    anon_data = data[data['MedicalRecordNum'].isin(anon_mrns)].copy()
    print(f"Sampled {len(anon_mrns)} patients ({len(anon_data)} rows) from pool of {n_samples}")

    # Anonymize per patient
    rng = np.random.RandomState(random_state)
    for mrn in anon_mrns:
        mask = anon_data['MedicalRecordNum'] == mrn
        anon_data.loc[mask, 'bw'] += rng.uniform(-0.2, 0.2)
        anon_data.loc[mask, 'gest_age'] += rng.randint(-7, 8)
        if rng.random() < 0.5:
            g1 = anon_data.loc[mask, 'gender_concept_id_8507'].values.copy()
            g2 = anon_data.loc[mask, 'gender_concept_id_8532'].values.copy()
            anon_data.loc[mask, 'gender_concept_id_8507'] = g2
            anon_data.loc[mask, 'gender_concept_id_8532'] = g1

    print(f"Anonymization applied: bw ±0.2, gest_age ±7, gender random swap")

    # Generate prompts
    if prompt_type in ['reasoning', 'both']:
        prompts = utils.generate_prompts_for_dataset(
            anon_data, max_history=max_history, prompt_type='reasoning',
            one_per_patient=True, random_state=random_state
        )
        utils.export_prompts_for_llm(prompts, output_dir=output_dir,
                                      filename_prefix="llm_prompts_reasoning", export_ground_truth=True)

    if prompt_type in ['simple', 'both']:
        prompts = utils.generate_prompts_for_dataset(
            anon_data, max_history=max_history, prompt_type='simple',
            one_per_patient=True, random_state=random_state
        )
        export_gt = prompt_type == 'simple'
        utils.export_prompts_for_llm(prompts, output_dir=output_dir,
                                      filename_prefix="llm_prompts_simple", export_ground_truth=export_gt)

    # Rename ground truth
    for prefix in ["llm_prompts_reasoning", "llm_prompts_simple"]:
        gt_src = f"{output_dir}/{prefix}_ground_truth.json"
        if os.path.exists(gt_src):
            os.rename(gt_src, f"{output_dir}/llm_ground_truth.json")
            print("Renamed ground truth to llm_ground_truth.json")
            break


def generate_single_patient_prompts(data, mrn, output_dir, max_history=7, rx_day=None, prompt_type='both'):
    """Generate prompts for a single patient (all days or up to rx_day)."""
    os.makedirs(output_dir, exist_ok=True)

    patient_data = data[data['MedicalRecordNum'] == mrn].sort_values('DateOrdered')

    if len(patient_data) == 0:
        print(f"ERROR: MRN {mrn} not found in data")
        return

    if rx_day is not None:
        patient_data = patient_data[patient_data['RxDay'] <= rx_day]

    print(f"Found {len(patient_data)} days for MRN {mrn}")
    print(f"RxDay range: {patient_data['RxDay'].min()} - {patient_data['RxDay'].max()}")

    # Generate prompts for ALL days of this patient (not one_per_patient)
    if prompt_type in ['reasoning', 'both']:
        prompts_reasoning = utils.generate_prompts_for_dataset(
            patient_data, max_history=max_history, prompt_type='reasoning',
            one_per_patient=False
        )
        utils.export_prompts_for_llm(prompts_reasoning, output_dir=output_dir,
                                      filename_prefix=f"llm_prompts_reasoning_mrn{mrn}",
                                      export_ground_truth=True)
        # Rename to shared ground truth
        os.rename(f"{output_dir}/llm_prompts_reasoning_mrn{mrn}_ground_truth.json",
                  f"{output_dir}/llm_ground_truth_mrn{mrn}.json")

    if prompt_type in ['simple', 'both']:
        prompts_simple = utils.generate_prompts_for_dataset(
            patient_data, max_history=max_history, prompt_type='simple',
            one_per_patient=False
        )
        export_gt = prompt_type == 'simple'  # only export if reasoning wasn't generated
        utils.export_prompts_for_llm(prompts_simple, output_dir=output_dir,
                                      filename_prefix=f"llm_prompts_simple_mrn{mrn}",
                                      export_ground_truth=export_gt)
        if export_gt:
            os.rename(f"{output_dir}/llm_prompts_simple_mrn{mrn}_ground_truth.json",
                      f"{output_dir}/llm_ground_truth_mrn{mrn}.json")

    print(f"Output saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Generate LLM prompts for TPN prediction")
    parser.add_argument("--mrn", type=int, default=None,
                        help="Single patient MRN (generates all days for this patient)")
    parser.add_argument("--rx_day", type=int, default=None,
                        help="Max RxDay to include (only with --mrn)")
    parser.add_argument("--max_history", type=int, default=7,
                        help="Max history days to include in each prompt (default: 7)")
    parser.add_argument("--prompt_type", choices=["reasoning", "simple", "both"], default="both",
                        help="Prompt type to generate (default: both)")
    parser.add_argument("--n_samples", type=int, default=5000,
                        help="Number of patients to sample in batch mode (default: 5000)")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory (default: prompts_pair/ or prompts_single/)")
    parser.add_argument("--random_state", type=int, default=42,
                        help="Random seed for reproducibility (default: 42)")
    parser.add_argument("--anonymize", action="store_true",
                        help="Generate anonymized subset (perturb bw, gest_age, gender)")
    parser.add_argument("--n_anon", type=int, default=100,
                        help="Number of anonymized patients to sub-sample (default: 100)")
    parser.add_argument("--list_mrns", action="store_true",
                        help="List available MRNs and exit")

    args = parser.parse_args()

    if args.list_mrns:
        mrns = data['MedicalRecordNum'].unique()
        print(f"Available MRNs ({len(mrns)} total):")
        for mrn in mrns[:20]:
            n_days = len(data[data['MedicalRecordNum'] == mrn])
            print(f"  {mrn} ({n_days} days)")
        print("  ...")
        return

    if args.mrn:
        # Single patient mode - use unfiltered data (all protocols)
        output_dir = args.output_dir or config.PROMPTS_SINGLE_DIR
        generate_single_patient_prompts(
            data_all, args.mrn, output_dir,
            max_history=args.max_history,
            rx_day=args.rx_day,
            prompt_type=args.prompt_type
        )
    elif args.anonymize:
        # Anonymized subset mode
        output_dir = args.output_dir or config.PROMPTS_PAIR_ANON_DIR
        generate_anonymized_batch_prompts(
            data, output_dir,
            n_samples=args.n_samples,
            n_anon=args.n_anon,
            max_history=args.max_history,
            random_state=args.random_state,
            prompt_type=args.prompt_type,
        )
    else:
        # Batch mode
        output_dir = args.output_dir or config.PROMPTS_PAIR_DIR
        generate_batch_prompts(
            data, output_dir,
            n_samples=args.n_samples,
            max_history=args.max_history,
            random_state=args.random_state
        )


if __name__ == "__main__":
    main()