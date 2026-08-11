"""
LLM prompt generation utilities for TPN data.
"""

def generate_patient_context(patient_data):
    """
    Generate patient chart context from patient data.

    Args:
        patient_data: DataFrame with patient rows sorted by RxDay, up to 7 days

    Returns:
        str: Formatted patient chart text (without the final question)
    """
    first_row = patient_data.iloc[0]

    # Gender
    if first_row['gender_concept_id_8507'] == 1:
        gender = "male"
    elif first_row['gender_concept_id_8532'] == 1:
        gender = "female"
    else:
        gender = "unknown"

    # Race
    race_map = {
        'race_concept_id_8515': 'Asian',
        'race_concept_id_8516': 'Black',
        'race_concept_id_8527': 'White',
        'race_concept_id_8557': 'Native American',
        'race_concept_id_8657': 'Other'
    }
    race = "unknown"
    for col, race_name in race_map.items():
        if first_row.get(col, 0) == 1:
            race = race_name
            break

    # Build patient profile text
    context = "PATIENT CHART\n"
    context += "=" * 60 + "\n\n"
    context += "DEMOGRAPHICS\n"
    context += f"  Sex: {gender.capitalize()}\n"
    context += f"  Race/Ethnicity: {race}\n"
    context += f"  Gestational Age at Birth: {first_row['gest_age']:.1f} weeks\n"
    context += f"  Birth Weight: {first_row['bw']*1000:.0f} g\n\n"

    num_days = len(patient_data)

    # Add each day's prescription history
    for i, (idx, row) in enumerate(patient_data.iterrows()):
        day_num = int(row['RxDay'])
        is_last_day = (i == num_days - 1)

        protocol = "Neonatal" if row['ProtocolName_NEONATAL'] == 1 else "Pediatric"
        line = "Central venous" if row['LineID_2'] == 1 else "Peripheral"
        if row['FatProduct_SMOFlipid_20'] == 1:
            fat_product = "SMOFlipid 20%"
        elif row['FatProduct_Intralipid_20'] == 1:
            fat_product = "Intralipid 20%"
        elif row['FatProduct_Omegaven_10'] == 1:
            fat_product = "Omegaven 10%"
        else:
            fat_product = "None"

        context += "-" * 60 + "\n"
        if is_last_day:
            context += f"DAY {day_num} OF TPN - TODAY (Day of Life: {row['day_since_birth']:.0f})\n"
        else:
            context += f"DAY {day_num} OF TPN (Day of Life: {row['day_since_birth']:.0f})\n"
        context += "-" * 60 + "\n\n"

        context += "VITALS\n"
        context += f"  Dosing Weight: {row['TodaysWeight']:.2f} kg\n\n"

        # Check for fresh labs - first day always shows labs, subsequent days check freshness
        lab_mapping = [
            ('fresh_Alb_lab_value', 'Alb_lab_value', 'Serum Albumin', 'g/dL'),
            ('fresh_Ca_lab_value', 'Ca_lab_value', 'Serum Calcium', 'mg/dL'),
            ('fresh_Cl_lab_value', 'Cl_lab_value', 'Serum Chloride', 'mmol/L'),
            ('fresh_CO2_lab_value', 'CO2_lab_value', 'Serum Carbon Dioxide (Bicarbonate)', 'mmol/L'),
            ('fresh_Glu_lab_value', 'Glu_lab_value', 'Blood Glucose', 'mg/dL'),
            ('fresh_K_lab_value', 'K_lab_value', 'Serum Potassium', 'mEq/L'),
            ('fresh_Mg_lab_value', 'Mg_lab_value', 'Serum Magnesium', 'mg/dL'),
            ('fresh_Na_lab_value', 'Na_lab_value', 'Serum Sodium', 'mmol/L'),
            ('fresh_PO4_lab_value', 'PO4_lab_value', 'Serum Phosphate', 'mg/dL'),
            ('fresh_BUN_lab_value', 'BUN_lab_value', 'Blood Urea Nitrogen', 'mg/dL'),
            ('fresh_Cr_lab_value', 'Cr_lab_value', 'Serum Creatinine', 'mg/dL'),
            ('fresh_Tri_lab_value', 'Tri_lab_value', 'Serum Triglycerides', 'mg/dL'),
            ('fresh_ALKP_lab_value', 'ALKP_lab_value', 'Alkaline Phosphatase', 'U/L'),
            ('fresh_ALT_lab_value', 'ALT_lab_value', 'Alanine Aminotransferase', 'U/L'),
            ('fresh_AST_lab_value', 'AST_lab_value', 'Aspartate Aminotransferase', 'U/L'),
            ('fresh_CaI_lab_value', 'CaI_lab_value', 'Ionized Calcium', 'mmol/L'),
        ]

        is_first_day = (i == 0)

        # Check if any fresh labs exist for this day
        has_any_fresh_lab = False
        if not is_first_day:
            for fresh_col, _, _, _ in lab_mapping:
                if fresh_col in row and row.get(fresh_col, 0) == 1:
                    has_any_fresh_lab = True
                    break

        context += "LABORATORY VALUES\n"
        if is_first_day:
            # First day: show all labs
            context += f"  Serum Albumin: {row['Alb_lab_value']} g/dL\n"
            context += f"  Serum Calcium: {row['Ca_lab_value']} mg/dL\n"
            context += f"  Serum Chloride: {row['Cl_lab_value']} mmol/L\n"
            context += f"  Serum Carbon Dioxide (Bicarbonate): {row['CO2_lab_value']} mmol/L\n"
            context += f"  Blood Glucose: {row['Glu_lab_value']} mg/dL\n"
            context += f"  Serum Potassium: {row['K_lab_value']} mEq/L\n"
            context += f"  Serum Magnesium: {row['Mg_lab_value']} mg/dL\n"
            context += f"  Serum Sodium: {row['Na_lab_value']} mmol/L\n"
            context += f"  Serum Phosphate: {row['PO4_lab_value']} mg/dL\n"
            context += f"  Blood Urea Nitrogen: {row['BUN_lab_value']} mg/dL\n"
            context += f"  Serum Creatinine: {row['Cr_lab_value']} mg/dL\n"
            context += f"  Serum Triglycerides: {row['Tri_lab_value']} mg/dL\n"
            context += f"  Alkaline Phosphatase: {row['ALKP_lab_value']} U/L\n"
            context += f"  Alanine Aminotransferase: {row['ALT_lab_value']} U/L\n"
            context += f"  Aspartate Aminotransferase: {row['AST_lab_value']} U/L\n"
            context += f"  Ionized Calcium: {row['CaI_lab_value']} mmol/L\n"
        elif not has_any_fresh_lab:
            # Not first day and no fresh labs
            context += "  No lab updates\n"
        else:
            # Not first day but has some fresh labs - show only fresh ones
            fresh_count = 0
            for fresh_col, lab_col, lab_name, unit in lab_mapping:
                if fresh_col in row and row.get(fresh_col, 0) == 1:
                    context += f"  {lab_name}: {row[lab_col]} {unit}\n"
                    fresh_count += 1
            not_updated = len(lab_mapping) - fresh_count
            if not_updated > 0:
                context += f"  (Other {not_updated} labs: no new values drawn)\n"
        context += "\n"

        context += "NUTRITION SUMMARY\n"
        context += f"  Total Fluid Goal: {row['FluidDose']:.1f} mL/kg/day (includes enteral, TPN, and other IV fluids)\n"
        context += f"  Enteral Volume: {row['EnteralTotalDose']:.1f} mL/kg/day\n"
        context += f"  Enteral Calories: {row['Enteral_kcal_per_kg']:.1f} kcal/kg/day\n\n"

        context += "TOTAL PARENTERAL NUTRITION ORDER\n"
        context += f"  Protocol: {protocol}\n"
        context += f"  Access: {line} line\n"
        context += f"  Total TPN Volume (including lipid): {row['TPNDose']:.1f} mL/kg/day\n"
        context += f"  Infusion Duration: {row['TPNHours']:.0f} hours\n"
        context += f"  Lipid Emulsion: {fat_product}\n\n"

        # Only show TPN composition for past days, not today
        if not is_last_day:
            context += "  Macronutrients:\n"
            context += f"    Lipid Dose: {row['FatDose']:.2f} g/kg/day\n"
            context += f"    Amino Acid Dose: {row['AADose']:.2f} g/kg/day\n"
            context += f"    Dextrose Concentration: {row['DexDoseEquiTotal']:.1f}%\n"
            context += f"    GIR: {row['GIR']:.2f} mg/kg/min\n\n"

            context += "  Electrolytes:\n"
            context += f"    Sodium: {row['Sodium']:.2f} mEq/kg/day\n"
            context += f"    Potassium: {row['Potassium']:.2f} mEq/kg/day\n"
            context += f"    Chloride: {row['Chloride']:.2f} mEq/kg/day\n"
            context += f"    Acetate: {row['Acetate']:.2f} mEq/kg/day\n"
            context += f"    Calcium: {row['Calcium']:.2f} mg/kg/day\n"
            context += f"    Phosphate: {row['Phosphate']:.2f} mmol/kg/day\n"
            context += f"    Magnesium: {row['Magnesium']:.2f} mEq/kg/day\n\n"

            context += "  Trace Elements & Additives:\n"
            context += f"    Zinc: {row['Zinc']:.2f} mcg/kg/day\n"
            context += f"    Copper: {row['Copper']:.2f} mcg/kg/day\n"
            context += f"    Selenium: {row['Selenium']:.2f} mcg/kg/day\n"
            context += f"    Levocarnitine: {row['Levocar']:.2f} mg/kg/day\n"
            context += f"    Famotidine: {row['Famotidine']:.2f} mg/kg/day\n"
            context += f"    Multivitamin: {row['MVITotal']:.2f} mL/day\n\n"

            context += f"CLINICAL OUTCOME: TPN-Associated Cholestasis = {'Yes' if row['max_chole_TPNEHR'] == 1 else 'No'}\n\n"

    return context


def generate_question():
    """
    Generate the question asking for TPN composition recommendation.

    Returns:
        str: The question text
    """
    question = "=" * 60 + "\n"
    question += "CLINICAL QUESTION\n"
    question += "=" * 60 + "\n\n"
    question += "Based on this patient's clinical history, laboratory values, and previous TPN prescriptions, "
    question += "what would be the appropriate TPN composition for today?\n\n"
    question += "Please recommend values for the following components:\n\n"
    question += "Macronutrients:\n"
    question += "  - Lipid Dose (g/kg/day)\n"
    question += "  - Amino Acid Dose (g/kg/day)\n"
    question += "  - Dextrose Concentration (%)\n"
    question += "  - GIR (mg/kg/min)\n\n"
    question += "Electrolytes:\n"
    question += "  - Sodium (mEq/kg/day)\n"
    question += "  - Potassium (mEq/kg/day)\n"
    question += "  - Chloride (mEq/kg/day)\n"
    question += "  - Acetate (mEq/kg/day)\n"
    question += "  - Calcium (mg/kg/day)\n"
    question += "  - Phosphate (mmol/kg/day)\n"
    question += "  - Magnesium (mEq/kg/day)\n\n"
    question += "Trace Elements & Additives:\n"
    question += "  - Zinc (mcg/kg/day)\n"
    question += "  - Copper (mcg/kg/day)\n"
    question += "  - Selenium (mcg/kg/day)\n"
    question += "  - Levocarnitine (mg/kg/day)\n"
    question += "  - Famotidine (mg/kg/day)\n"
    question += "  - Multivitamin (mL/day)\n"
    return question


def generate_prompt(patient_data):
    """
    Generate the full prompt combining context and question.

    Args:
        patient_data: DataFrame with patient rows sorted by RxDay, up to 7 days

    Returns:
        str: Full prompt text
    """
    context = generate_patient_context(patient_data)
    question = generate_question()
    return context + question


def generate_simple_prompt(patient_data):
    """
    Generate a simple direct prompt for TPN prediction without reasoning pipeline.

    Args:
        patient_data: DataFrame with patient rows sorted by RxDay, up to 7 days

    Returns:
        str: Simple prompt text
    """
    context = generate_patient_context(patient_data)

    simple_template = """You are a NICU clinical team member (neonatologist, dietitian, or pharmacist) reviewing this patient's chart to write today's TPN order.

{context}

Based on this patient's profile, labs, and TPN history, what TPN composition should we order for today?

Output your answer as JSON only:
```json
{{
  "index": ,
  "FatDose": ,
  "AADose": ,
  "DexDoseEquiTotal": ,
  "GIR": ,
  "Sodium": ,
  "Potassium": ,
  "Chloride": ,
  "Acetate": ,
  "Calcium": ,
  "Phosphate": ,
  "Magnesium": ,
  "Zinc": ,
  "Copper": ,
  "Selenium": ,
  "Levocar": ,
  "Famotidine": ,
  "MVITotal":
}}
```

Units: FatDose/AADose (g/kg/day), DexDoseEquiTotal (%), GIR (mg/kg/min), Na/K/Cl/Acetate/Mg (mEq/kg/day), Ca (mg/kg/day), Phosphate (mmol/kg/day), Zn/Cu/Se (mcg/kg/day), Levocar/Famotidine (mg/kg/day), MVITotal (mL/day)
"""
    return simple_template.format(context=context)


def generate_reasoning_prompt(patient_data):
    """
    Generate prompt with structured clinical reasoning for TPN prediction.
    Comprehensive NICU team perspective: dietitian, NNP, and pharmacist.

    Args:
        patient_data: DataFrame with patient rows sorted by RxDay, up to 7 days

    Returns:
        str: Full prompt text with reasoning structure
    """
    context = generate_patient_context(patient_data)

    reasoning_template = """You are the NICU nutrition support team reviewing this patient for today's TPN order. Your team includes:
- Neonatal Dietitian: growth optimization, caloric/protein goals, enteral-parenteral balance
- Neonatal Nurse Practitioner (NNP): clinical status, fluid management, feeding tolerance
- Clinical Pharmacist: electrolytes, acid-base, drug dosing, compatibility, trace elements

{context}

============================================================
CLINICAL DECISION TASK
============================================================

Given today's fluid goal, enteral volume, TPN volume, infusion duration, line type, and lipid product (provided above), determine the appropriate TPN composition.

Reason through today's TPN order systematically:

**1. GROWTH & NUTRITIONAL STATUS (Dietitian)**
   - What is this infant's gestational age category and current corrected age?
   - How does birth weight compare to gestational age norms (AGA/SGA/LGA)?
   - What is the current weight trend - appropriate weight loss/gain for day of life?
   - What is the growth velocity and how does it compare to expected for this population?
   - Is this infant at risk for or showing signs of extrauterine growth restriction?
   - What weight-for-age z-score trajectory do you see (Fenton or WHO curves)?

**2. CALORIC & MACRONUTRIENT ANALYSIS (Dietitian)**
   - What caloric goal is appropriate for this patient's gestational age and clinical status?
   - Given today's enteral volume and caloric density, how many kcal/kg/day from enteral?
   - How much of the caloric goal must come from TPN?
   - Caloric contribution considerations:
     * What GIR would provide appropriate dextrose-derived calories?
     * What lipid dose provides adequate fat calories while considering triglyceride status?
     * What amino acid dose meets protein goals for growth?
   - What is the non-protein calorie to nitrogen ratio and is it adequate for protein sparing?
   - How should TPN macronutrients adjust as enteral feeds are advancing?

**3. PROTEIN ASSESSMENT (Dietitian)**
   - What protein intake is needed for this infant's weight and gestational age?
   - What is total protein from enteral + parenteral sources?
   - How does BUN trend inform protein tolerance (considering hydration and renal function)?
   - Is current amino acid dosing supporting adequate lean mass accretion?

**4. FLUID DISTRIBUTION (NNP)**
   - Given today's total fluid goal, enteral volume, and any other IV fluids, what TPN volume remains?
   - Is the patient on fluid restriction or liberalization, and how does this affect TPN concentration?
   - How does today compare to previous days - is fluid advancing, stable, or restricting?
   - As enteral feeds progress, how is the transition being managed?

**5. GLUCOSE MANAGEMENT (NNP/Pharmacist)**
   - What does the blood glucose trend suggest about glucose tolerance?
   - Is current GIR appropriate for this patient's age and clinical status?
   - Does line type (central vs peripheral) constrain dextrose concentration options?
   - Any signs of hyperglycemia requiring GIR adjustment or hypoglycemia requiring increase?

**6. LIPID CONSIDERATIONS (Dietitian/Pharmacist)**
   - Given today's prescribed lipid product and the patient's clinical status, what dose is appropriate?
   - What does the triglyceride level indicate about lipid clearance?
   - How do liver function trends (direct bilirubin, enzymes) factor into lipid dosing?
   - For this patient's day on TPN, is there concern for essential fatty acid adequacy?

**7. ELECTROLYTE MANAGEMENT (Pharmacist)**
   - SODIUM: What does serum Na and trend suggest? What maintenance or correction is needed considering renal maturity?
   - POTASSIUM: Given serum K and renal function, what dose is appropriate? Any relationship to concurrent Mg status?
   - CHLORIDE vs ACETATE: What does CO2/bicarbonate indicate about acid-base status? How should Cl:Acetate ratio be adjusted?
   - CALCIUM: What does ionized Ca suggest? What dose supports bone mineralization for this gestational age?
   - PHOSPHORUS: What does serum phosphate indicate? Is Ca:Phos ratio appropriate for bone health while maintaining solubility?
   - MAGNESIUM: What does serum Mg suggest? How does it relate to Ca and K homeostasis?

**8. HEPATIC & RENAL FUNCTION (NNP/Pharmacist)**
   - What do liver enzyme and bilirubin trends suggest about TPN-associated liver disease risk?
   - If cholestasis is present or developing, how should this influence today's order?
   - What does renal function (BUN/Cr) indicate about electrolyte handling and protein tolerance?

**9. TRACE ELEMENTS & ADDITIVES (Pharmacist)**
   - ZINC: What dose is appropriate for this gestational age? Any factors suggesting increased needs (GI losses, poor growth, wound healing)?
   - COPPER: What dose is appropriate? Should it be modified based on hepatic function?
   - SELENIUM: What dose is appropriate for antioxidant needs, especially if on prolonged TPN?
   - LEVOCARNITINE: Given gestational age, duration on TPN, and lipid regimen, is supplementation indicated? What dose?
   - FAMOTIDINE: Is stress ulcer prophylaxis indicated for this patient? Risk-benefit consideration?
   - MULTIVITAMIN: What dose is appropriate for this patient's weight?

**10. SUMMARY OF CLINICAL REASONING**
   - Review the relationship between past TPN orders and subsequent lab values - did previous interventions achieve the desired effect?
   - Evaluate growth trajectory in context of nutrition provided - is the patient responding appropriately to current TPN composition?
   - What are the key clinical drivers for today's TPN composition?
   - Based on trends (labs, growth, clinical status), what specific changes from previous day are indicated and why?
   - What requires close monitoring going forward?

**11. FINAL TPN RECOMMENDATION**

After your reasoning, you MUST output your final answer starting with exactly "FINAL ANSWER:" followed by the JSON block.
Include the patient index from the prompt in your response.

FINAL ANSWER:
```json
{{
  "index": ,
  "FatDose": ,
  "AADose": ,
  "DexDoseEquiTotal": ,
  "GIR": ,
  "Sodium": ,
  "Potassium": ,
  "Chloride": ,
  "Acetate": ,
  "Calcium": ,
  "Phosphate": ,
  "Magnesium": ,
  "Zinc": ,
  "Copper": ,
  "Selenium": ,
  "Levocar": ,
  "Famotidine": ,
  "MVITotal":
}}
```

Units (for reference, do not include in JSON):
- FatDose: g/kg/day
- AADose: g/kg/day
- DexDoseEquiTotal: %
- GIR: mg/kg/min
- Sodium, Potassium, Chloride, Acetate, Magnesium: mEq/kg/day
- Calcium: mg/kg/day
- Phosphate: mmol/kg/day
- Zinc, Copper, Selenium: mcg/kg/day
- Levocar, Famotidine: mg/kg/day
- MVITotal: mL/day
"""
    return reasoning_template.format(context=context)


import json


def export_prompts_for_llm(all_prompts, output_dir=".", filename_prefix="llm_prompts", export_ground_truth=True):
    """
    Export prompts for LLM evaluation (without ground truth to prevent peeking).

    Creates:
    - {filename_prefix}.json: Contains index and prompt only (share with LLM)
    - {filename_prefix}_ground_truth.json: Contains index, mrn, rx_day, ground_truth (if export_ground_truth=True)

    Args:
        all_prompts: List of dicts from generate_prompts_for_dataset
        output_dir: Directory to save files
        filename_prefix: Prefix for output files (default: "llm_prompts")
        export_ground_truth: Whether to export ground truth file (default: True)

    Returns:
        str or tuple: prompts_path, or (prompts_path, ground_truth_path) if export_ground_truth=True
    """
    prompts_for_llm = []
    ground_truth_data = []

    for i, item in enumerate(all_prompts):
        prompt_with_index = f"PATIENT INDEX: {i}\n\n{item['prompt']}"
        prompts_for_llm.append({
            "index": i,
            "prompt": prompt_with_index
        })
        # Convert numpy types to native Python for JSON serialization
        gt = {k: float(v) for k, v in item['ground_truth'].items()}
        gt_entry = {
            "index": i,
            "mrn": int(item['mrn']) if hasattr(item['mrn'], 'item') else item['mrn'],
            "rx_day": int(item['rx_day']) if hasattr(item['rx_day'], 'item') else item['rx_day'],
        }
        # Add date_ordered and order_num if available
        if 'date_ordered' in item and item['date_ordered'] is not None:
            gt_entry["date_ordered"] = str(item['date_ordered'])
        if 'order_num' in item and item['order_num'] is not None:
            gt_entry["order_num"] = int(item['order_num']) if hasattr(item['order_num'], 'item') else item['order_num']
        gt_entry["ground_truth"] = gt
        ground_truth_data.append(gt_entry)

    prompts_path = f"{output_dir}/{filename_prefix}.json"
    with open(prompts_path, 'w') as f:
        json.dump(prompts_for_llm, f, indent=2)
    print(f"Saved {len(prompts_for_llm)} prompts to {prompts_path}")

    if export_ground_truth:
        ground_truth_path = f"{output_dir}/{filename_prefix}_ground_truth.json"
        with open(ground_truth_path, 'w') as f:
            json.dump(ground_truth_data, f, indent=2)
        print(f"Saved ground truth to {ground_truth_path}")
        return prompts_path, ground_truth_path

    return prompts_path


def generate_prompts_from_ground_truth(data, ground_truth_path, max_history=7, prompt_type='simple'):
    """
    Generate prompts for specific mrn/rx_day pairs from a ground truth file.

    Args:
        data: Full DataFrame with all patients
        ground_truth_path: Path to ground truth JSON with mrn/rx_day pairs
        max_history: Maximum number of PAST days to include (default 7)
        prompt_type: 'reasoning', 'simple', or None

    Returns:
        list of dicts: [{'mrn': ..., 'rx_day': ..., 'prompt': ..., 'ground_truth': ...}, ...]
    """
    with open(ground_truth_path, 'r') as f:
        gt_data = json.load(f)

    # Determine prompt function
    if prompt_type == 'simple':
        prompt_func = generate_simple_prompt
    elif prompt_type == 'reasoning':
        prompt_func = generate_reasoning_prompt
    else:
        prompt_func = generate_prompt

    results = []

    for item in gt_data:
        mrn = item['mrn']
        rx_day = item['rx_day']

        patient_all_days = data[data['MedicalRecordNum'] == mrn].sort_values('DateOrdered')

        if len(patient_all_days) == 0:
            print(f"Warning: MRN {mrn} not found in data")
            continue

        # Find the index of the target rx_day
        target_idx = patient_all_days[patient_all_days['RxDay'] == rx_day].index
        if len(target_idx) == 0:
            print(f"Warning: RxDay {rx_day} not found for MRN {mrn}")
            continue

        # Get position in sorted patient data
        i = patient_all_days.index.get_loc(target_idx[0])

        # Get up to max_history PAST days + current day
        start_idx = max(0, i - max_history)
        patient_data = patient_all_days.iloc[start_idx:i+1].copy()

        current_row = patient_data.iloc[-1]

        # Generate prompt
        prompt = prompt_func(patient_data)

        # Extract ground truth
        ground_truth = {
            'FatDose': current_row['FatDose'],
            'AADose': current_row['AADose'],
            'DexDoseEquiTotal': current_row['DexDoseEquiTotal'],
            'GIR': current_row['GIR'],
            'Sodium': current_row['Sodium'],
            'Potassium': current_row['Potassium'],
            'Chloride': current_row['Chloride'],
            'Acetate': current_row['Acetate'],
            'Calcium': current_row['Calcium'],
            'Phosphate': current_row['Phosphate'],
            'Magnesium': current_row['Magnesium'],
            'Zinc': current_row['Zinc'],
            'Copper': current_row['Copper'],
            'Selenium': current_row['Selenium'],
            'Levocar': current_row['Levocar'],
            'Famotidine': current_row['Famotidine'],
            'MVITotal': current_row['MVITotal'],
        }

        results.append({
            'mrn': mrn,
            'rx_day': rx_day,
            'date_ordered': current_row.get('DateOrdered', None),
            'order_num': current_row.get('OrderNum', None),
            'prompt': prompt,
            'ground_truth': ground_truth
        })

    return results


def generate_prompts_for_dataset(data, max_history=7, use_reasoning=False, prompt_type=None, one_per_patient=False, random_state=42):
    """
    Generate prompts for each row in the dataset.

    For each row, looks back up to max_history days for the same patient.

    Args:
        data: Full DataFrame with all patients
        max_history: Maximum number of PAST days to include (default 7). Today is added on top.
        use_reasoning: If True, use generate_reasoning_prompt; else use generate_prompt (deprecated, use prompt_type)
        prompt_type: 'reasoning', 'simple', or None (default). Overrides use_reasoning if set.
        one_per_patient: If True, randomly select 1 day per patient (with up to max_history past days)
        random_state: Random seed for reproducibility when one_per_patient=True

    Returns:
        list of dicts: [{'mrn': ..., 'rx_day': ..., 'prompt': ..., 'ground_truth': ...}, ...]
    """
    import random

    if random_state is not None:
        random.seed(random_state)

    results = []

    # Determine prompt function
    if prompt_type == 'simple':
        prompt_func = generate_simple_prompt
    elif prompt_type == 'reasoning' or use_reasoning:
        prompt_func = generate_reasoning_prompt
    else:
        prompt_func = generate_prompt

    for mrn in data['MedicalRecordNum'].unique():
        patient_all_days = data[data['MedicalRecordNum'] == mrn].sort_values('DateOrdered')

        if one_per_patient:
            indices = [random.randint(0, len(patient_all_days) - 1)]
        else:
            indices = range(len(patient_all_days))

        for i in indices:
            # Get up to max_history PAST days + current day (the one we're predicting)
            start_idx = max(0, i - max_history)
            patient_data = patient_all_days.iloc[start_idx:i+1].copy()

            if len(patient_data) < 1:
                continue

            current_row = patient_data.iloc[-1]
            rx_day = current_row['RxDay']
            date_ordered = current_row.get('DateOrdered', None)
            order_num = current_row.get('OrderNum', None)

            # Generate prompt
            prompt = prompt_func(patient_data)

            # Extract ground truth for the last day (what we're asking to predict)
            ground_truth = {
                'FatDose': current_row['FatDose'],
                'AADose': current_row['AADose'],
                'DexDoseEquiTotal': current_row['DexDoseEquiTotal'],
                'GIR': current_row['GIR'],
                'Sodium': current_row['Sodium'],
                'Potassium': current_row['Potassium'],
                'Chloride': current_row['Chloride'],
                'Acetate': current_row['Acetate'],
                'Calcium': current_row['Calcium'],
                'Phosphate': current_row['Phosphate'],
                'Magnesium': current_row['Magnesium'],
                'Zinc': current_row['Zinc'],
                'Copper': current_row['Copper'],
                'Selenium': current_row['Selenium'],
                'Levocar': current_row['Levocar'],
                'Famotidine': current_row['Famotidine'],
                'MVITotal': current_row['MVITotal'],
            }

            results.append({
                'mrn': mrn,
                'rx_day': rx_day,
                'date_ordered': date_ordered,
                'order_num': order_num,
                'prompt': prompt,
                'ground_truth': ground_truth
            })

    return results
