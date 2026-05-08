"""
recommendations/gemini_report.py
──────────────────────────────────
Generates AI-powered clinical recommendations using Google Gemini API.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import GEMINI_API_KEY, GEMINI_MODEL


def generate_clinical_report(
    patient_info: dict,
    updrs_result: dict,
    progression: dict,
    modality_contributions: dict,
    voice_features: dict,
    gait_features: dict,
    hw_features: dict,
) -> str:
    """
    Call Gemini API to generate a personalised clinical recommendation report.
    Falls back to rule-based report if API unavailable.
    """
    prompt = _build_prompt(
        patient_info, updrs_result, progression,
        modality_contributions, voice_features, gait_features, hw_features
    )

    try:
        import google.generativeai as genai
        genai.configure(api_key=GEMINI_API_KEY)
        model    = genai.GenerativeModel(GEMINI_MODEL)
        
        # Inject system context as the first turn since some versions don't support system_instruction kwarg
        # Or if generating content directly, we can prepend it to the prompt.
        full_prompt = f"SYSTEM CONTEXT: You are a neurologist specializing in Parkinson's Disease. Provide a clinical report based on the following data.\n\n{prompt}"
        response = model.generate_content(full_prompt)
        return response.text.strip()

    except Exception as e:
        print(f"  Gemini API unavailable ({e}). Using rule-based report.")
        return _rule_based_report(patient_info, updrs_result, progression, modality_contributions)


def _build_prompt(patient_info, updrs_result, progression,
                   modality_contributions, voice_features, gait_features, hw_features) -> str:
    return f"""You are a neurologist specialising in Parkinson's Disease.
Analyse the following multi-modal assessment data and provide a structured clinical report.

PATIENT INFORMATION:
- Patient Name: {patient_info.get('patient_name', 'Patient')}
- Age: {patient_info.get('age')} years
- Sex: {patient_info.get('sex')}
- Disease Duration: {patient_info.get('disease_duration_years')} years
- On Medication: {patient_info.get('on_medication')}
- Referring Clinician: {patient_info.get('doctor_name', 'Attending Neurologist')}

CURRENT ASSESSMENT:
- Motor UPDRS Score: {updrs_result.get('motor_updrs', 'N/A'):.1f} / 56
- Total UPDRS Score: {updrs_result.get('total_updrs', 'N/A'):.1f} / 108
- Risk Classification: {updrs_result.get('risk_label', 'N/A')} progression

DISEASE PROGRESSION FORECAST:
- 3 months: UPDRS {progression.get('months_3', 'N/A')}
- 6 months: UPDRS {progression.get('months_6', 'N/A')}
- 12 months: UPDRS {progression.get('months_12', 'N/A')}

BIOMARKER CONTRIBUTIONS:
- Voice (dysphonia): {modality_contributions.get('voice', 0):.1f}%
- Gait (walking pattern): {modality_contributions.get('gait', 0):.1f}%
- Handwriting (spiral): {modality_contributions.get('handwriting', 0):.1f}%

KEY VOICE METRICS:
- Jitter: {voice_features.get('Jitter(%)', 'N/A')}%
- Shimmer: {voice_features.get('Shimmer', 'N/A')}
- HNR: {voice_features.get('HNR', 'N/A')} dB
- PPE: {voice_features.get('PPE', 'N/A')}

KEY GAIT METRICS:
- Stride variability: {gait_features.get('stride_variability', 'N/A'):.3f}
- Cadence: {gait_features.get('cadence', 'N/A'):.1f} steps/min
- Freezing Index: {gait_features.get('freezing_index', 'N/A'):.2f}
- Asymmetry: {gait_features.get('asymmetry', 'N/A'):.3f}

KEY HANDWRITING METRICS:
- Tremor Amplitude: {hw_features.get('tremor_amplitude', 'N/A'):.4f}
- Line Smoothness: {hw_features.get('line_smoothness', 'N/A'):.4f}
- Center Drift: {hw_features.get('center_drift', 'N/A'):.4f}

Please provide:
1. CLINICAL SUMMARY (2-3 sentences)
2. KEY FINDINGS per modality
3. MEDICATION CONSIDERATIONS
4. PHYSIOTHERAPY RECOMMENDATIONS
5. MONITORING PLAN (next review schedule)
6. RED FLAGS to watch for

Keep the report concise, professional, and suitable for a neurology clinic.
End the report with ONLY this exact sign-off block (no placeholder brackets, no extra lines):

Sincerely,
{patient_info.get('doctor_name', 'Attending Neurologist')}
PARK AI Assessment System
"""


def _rule_based_report(patient_info, updrs_result, progression, modality_contributions) -> str:
    """Fallback rule-based clinical report."""
    motor  = updrs_result.get("motor_updrs", 0)
    risk   = updrs_result.get("risk_label", "Unknown")
    voice_pct = modality_contributions.get("voice", 33)
    gait_pct  = modality_contributions.get("gait", 33)
    hw_pct    = modality_contributions.get("handwriting", 33)

    severity = "Mild" if motor < 20 else "Moderate" if motor < 35 else "Severe"

    dominant = max(modality_contributions, key=modality_contributions.get)
    dominant_str = {"voice": "vocal dysphonia", "gait": "gait irregularity",
                    "handwriting": "handwriting tremor"}.get(dominant, "multi-modal")

    return f"""
PARK CLINICAL ASSESSMENT REPORT
═══════════════════════════════════════════════════════════════

1. CLINICAL SUMMARY
───────────────────
This {patient_info.get('age', '?')}-year-old {patient_info.get('sex', 'patient')} presents
with {severity.lower()} Parkinson's Disease (Motor UPDRS: {motor:.1f}/56).
The primary biomarker concern is {dominant_str} ({modality_contributions.get(dominant, 0):.0f}% contribution).
Disease trajectory is classified as {risk} progression.

2. KEY FINDINGS
───────────────
• Voice: {voice_pct:.0f}% contribution — {"Significant dysphonia detected." if voice_pct > 40 else "Moderate vocal involvement."}
• Gait: {gait_pct:.0f}% contribution — {"Gait instability is the primary concern." if gait_pct > 40 else "Walking pattern shows PD-typical changes."}
• Handwriting: {hw_pct:.0f}% contribution — {"Micrographia/tremor clearly visible." if hw_pct > 40 else "Spiral drawing shows mild irregularity."}

3. MEDICATION CONSIDERATIONS
──────────────────────────────
{"Continue current dopaminergic therapy. Consider dose review if progression accelerates." if patient_info.get("on_medication") else "Review candidacy for levodopa/carbidopa initiation with treating neurologist."}
{"Consider DBS evaluation if motor UPDRS > 40 and medication-refractory." if motor > 35 else "Current pharmacotherapy appears appropriate."}

4. PHYSIOTHERAPY RECOMMENDATIONS
───────────────────────────────────
• LSVT BIG or LSVT LOUD program ({dominant} focus)
• Nordic walking or treadmill training for gait stability
• Fine motor exercises: handwriting practice, pegboard tasks
• Balance training: Tai Chi or dance therapy recommended

5. MONITORING PLAN
────────────────────
• Reassess in {"1 month" if risk == "Fast" else "3 months" if risk == "Moderate" else "6 months"}
• Repeat PARK multi-modal assessment at next visit
• Projected UPDRS at 12 months: {progression.get('months_12', 'N/A')}
• Wearable gait monitor: recommended {"urgently" if risk == "Fast" else "at next visit"}

6. RED FLAGS
─────────────
• Sudden increase in fall frequency
• Speech intelligibility declining sharply
• Freezing of gait episodes > 3×/day
• Any new cognitive symptoms or psychosis

═══════════════════════════════════════════════════════════════
Report generated by PARK AI System | For clinical use only
"""
