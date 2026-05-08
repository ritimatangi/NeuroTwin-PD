"""
preprocessing/patient_encoder.py
──────────────────────────────────
Encodes patient clinical metadata into a numeric feature vector.
"""

import numpy as np


def encode_patient(age: float, sex: int, disease_duration_years: float,
                   on_medication: int) -> np.ndarray:
    """
    Normalise and encode patient metadata.
    Returns float32 vector of shape (4,).

    Parameters
    ----------
    age                   : patient age in years (18–100)
    sex                   : 0 = Male, 1 = Female
    disease_duration_years: years since PD diagnosis (0–30)
    on_medication         : 1 = currently on levodopa or equivalent
    """
    age_norm      = np.clip((age - 18) / (100 - 18), 0, 1)
    sex_norm      = float(sex)
    dur_norm      = np.clip(disease_duration_years / 30.0, 0, 1)
    med_norm      = float(on_medication)

    return np.array([age_norm, sex_norm, dur_norm, med_norm], dtype=np.float32)


def decode_patient(vec: np.ndarray) -> dict:
    """Reverse encode for display purposes."""
    return {
        "age":                    round(float(vec[0]) * (100 - 18) + 18, 1),
        "sex":                    "Male" if vec[1] < 0.5 else "Female",
        "disease_duration_years": round(float(vec[2]) * 30, 1),
        "on_medication":          bool(vec[3] > 0.5),
    }
