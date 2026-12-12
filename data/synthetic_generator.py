"""
synthetic_generator.py

NOT real patient data. Schema-identical stand-in used ONLY to validate
mechanisms (attack/defense behavior) at a scale the 99-patient real MIMIC-IV
Demo cannot support with statistical power. Every number from this generator
must be labeled "synthetic (mechanism validation only)" in the paper.
"""
import numpy as np
import pandas as pd

FEATURE_COLS = [
    "White_Blood_Cells", "Hemoglobin", "Platelet_Count",
    "Lactate_Dehydrogenase_(LD)", "Alkaline_Phosphatase",
    "Calcium_Total", "Albumin", "Creatinine", "Bilirubin_Total",
    "anchor_age", "gender_M",
]

_RANGES = {
    "White_Blood_Cells": (4.0, 11.0, 1.5), "Hemoglobin": (12.0, 17.0, 1.8),
    "Platelet_Count": (150, 400, 60), "Lactate_Dehydrogenase_(LD)": (140, 280, 40),
    "Alkaline_Phosphatase": (44, 147, 25), "Calcium_Total": (8.5, 10.5, 0.6),
    "Albumin": (3.4, 5.4, 0.5), "Creatinine": (0.6, 1.3, 0.3), "Bilirubin_Total": (0.1, 1.2, 0.3),
}


def generate_synthetic_mimic_like(n_patients: int = 2000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    label = rng.binomial(1, 0.20, size=n_patients)

    data = {"subject_id": np.arange(200000, 200000 + n_patients),
            "hadm_id": np.arange(300000, 300000 + n_patients)}
    for col, (lo, hi, sd) in _RANGES.items():
        mid = (lo + hi) / 2
        base = rng.normal(mid, sd, size=n_patients)
        if col in ("Lactate_Dehydrogenase_(LD)", "Alkaline_Phosphatase", "Bilirubin_Total"):
            base += label * rng.normal(60, 15, size=n_patients)
        elif col in ("Hemoglobin", "Albumin", "Platelet_Count"):
            base -= label * rng.normal(0.15 * mid, 0.05 * mid, size=n_patients)
        data[col] = base

    data["anchor_age"] = rng.integers(18, 90, size=n_patients)
    data["gender_M"] = rng.binomial(1, 0.5, size=n_patients)
    data["label"] = label
    df = pd.DataFrame(data)
    return df[["subject_id", "hadm_id"] + FEATURE_COLS + ["label"]]
