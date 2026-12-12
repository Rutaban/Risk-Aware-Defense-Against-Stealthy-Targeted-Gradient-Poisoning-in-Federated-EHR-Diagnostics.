"""
mimic_loader.py

Leak-safe loader against the real MIMIC-IV table schema, addressing the
integrity checklist in the research blueprint:

  - Features are restricted to labs charted within the first 24 hours of
    admission (index time = admittime + 24h), so no post-prediction
    information enters the feature vector. This is the single biggest
    correctness fix relative to the prior draft, which pooled a patient's
    ENTIRE admission's lab values (a leakage risk: values recorded after
    the oncology diagnosis was already known/acted on).
  - Splitting and federated partitioning is done at the PATIENT (subject_id)
    level, not the admission level, so the same patient's multiple
    admissions cannot appear in both train and test, or in two different
    simulated hospitals.
  - Clinical task: oncology-marker-positive admission (malignant-neoplasm
    ICD chapter) vs. not, at the 24h-post-admission index time.

Task-selection note (documented per blueprint Section 5): in-hospital
mortality (hospital_expire_flag) was considered, per the blueprint's own
suggestion, but rejected: it occurs in only 15/275 demo admissions (5.5%),
too sparse to partition meaningfully across 6 simulated hospitals. The
oncology-marker target (53/252 admissions with a valid 24h lab window,
21.0%) is retained as the better-powered choice at this cohort size.
Mortality prediction is flagged as the natural target once full,
credentialed MIMIC-IV is available (thousands of admissions).
"""
import os
import hashlib
import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "raw", "hosp")
INDEX_WINDOW_HOURS = 24

ONCOLOGY_ICD10_PREFIXES = tuple(f"C{i:02d}" for i in range(0, 97))
ONCOLOGY_ICD9_PREFIXES = tuple(str(i) for i in range(140, 209))

RELEVANT_LAB_LABELS = [
    "White Blood Cells", "Hemoglobin", "Platelet Count",
    "Lactate Dehydrogenase (LD)", "Alkaline Phosphatase",
    "Calcium, Total", "Albumin", "Creatinine", "Bilirubin, Total",
]
FEATURE_COLS = [c.replace(" ", "_").replace(",", "") for c in RELEVANT_LAB_LABELS] + ["anchor_age", "gender_M"]


def _is_oncology_code(icd_code, icd_version) -> int:
    if icd_version == 10:
        return int(str(icd_code).startswith(ONCOLOGY_ICD10_PREFIXES))
    return int(str(icd_code).startswith(ONCOLOGY_ICD9_PREFIXES))


def real_data_available() -> bool:
    required = ["patients.csv", "admissions.csv", "diagnoses_icd.csv", "labevents.csv", "d_labitems.csv"]
    return all(os.path.exists(os.path.join(DATA_DIR, f)) for f in required)


def _manifest_hash(data_dir: str) -> str:
    h = hashlib.sha256()
    for fname in sorted(os.listdir(data_dir)):
        path = os.path.join(data_dir, fname)
        if os.path.isfile(path):
            with open(path, "rb") as f:
                h.update(f.read())
    return h.hexdigest()


def load_real_mimic_iv(data_dir: str = DATA_DIR) -> pd.DataFrame:
    patients = pd.read_csv(os.path.join(data_dir, "patients.csv"))
    admissions = pd.read_csv(os.path.join(data_dir, "admissions.csv"), parse_dates=["admittime"])
    diagnoses = pd.read_csv(os.path.join(data_dir, "diagnoses_icd.csv"))
    labevents = pd.read_csv(os.path.join(data_dir, "labevents.csv"), parse_dates=["charttime"])
    d_labitems = pd.read_csv(os.path.join(data_dir, "d_labitems.csv"))

    # --- Label: oncology-marker chapter diagnosis anywhere in the admission ---
    diagnoses["oncology_flag"] = diagnoses.apply(
        lambda r: _is_oncology_code(r["icd_code"], r["icd_version"]), axis=1
    )
    label = (diagnoses.groupby("hadm_id")["oncology_flag"].max()
             .reset_index().rename(columns={"oncology_flag": "label"}))

    # --- Features: labs charted within INDEX_WINDOW_HOURS of admittime only ---
    admissions = admissions[["subject_id", "hadm_id", "admittime"]]
    lab_ids = d_labitems[d_labitems["label"].isin(RELEVANT_LAB_LABELS)]
    labs = labevents.merge(lab_ids[["itemid", "label"]], on="itemid", how="inner")
    labs = labs.merge(admissions, on=["subject_id", "hadm_id"], how="inner")
    labs["hours_from_admit"] = (labs["charttime"] - labs["admittime"]).dt.total_seconds() / 3600.0
    labs_early = labs[(labs["hours_from_admit"] >= 0) & (labs["hours_from_admit"] <= INDEX_WINDOW_HOURS)]

    lab_wide = (labs_early.groupby(["hadm_id", "label"])["valuenum"]
                .mean().unstack("label").reset_index())

    df = admissions.merge(patients, on="subject_id", how="left")
    df = df.merge(lab_wide, on="hadm_id", how="inner")  # require >=1 early lab -> a real, index-time-safe cohort
    df = df.merge(label, on="hadm_id", how="left")
    df["label"] = df["label"].fillna(0).astype(int)

    for col in RELEVANT_LAB_LABELS:
        if col not in df.columns:
            df[col] = np.nan
    df[RELEVANT_LAB_LABELS] = df[RELEVANT_LAB_LABELS].fillna(df[RELEVANT_LAB_LABELS].median())
    df["anchor_age"] = df["anchor_age"].fillna(df["anchor_age"].median())
    df["gender_M"] = (df["gender"] == "M").astype(int)

    out = df[["subject_id", "hadm_id"] + RELEVANT_LAB_LABELS + ["anchor_age", "gender_M", "label"]].dropna()
    out = out.rename(columns={c: c.replace(" ", "_").replace(",", "") for c in out.columns})
    out.attrs["source"] = "real_mimic_iv_24h_window"
    out.attrs["sha256_manifest"] = _manifest_hash(data_dir)
    out.attrs["index_window_hours"] = INDEX_WINDOW_HOURS
    return out.reset_index(drop=True)


def load_dataset() -> pd.DataFrame:
    if real_data_available():
        df = load_real_mimic_iv()
        print(f"[data] Real MIMIC-IV Demo, 24h-index-window features: {df.shape[0]} admissions, "
              f"{df['subject_id'].nunique()} unique patients, "
              f"{df['label'].mean()*100:.1f}% oncology-positive.")
        return df
    print("[data] Real MIMIC-IV files not found -- falling back to schema-accurate synthetic data.")
    from synthetic_generator import generate_synthetic_mimic_like
    df = generate_synthetic_mimic_like(n_patients=2000, seed=42)
    df.attrs["source"] = "synthetic_fallback"
    return df


def patient_level_split(df: pd.DataFrame, seed: int, train_frac=0.60, server_val_frac=0.20):
    """Split at subject_id level: TRAIN (partitioned into hospital clients),
    SERVER_VAL (server-held, used only by the defense's Clinical Impact Score),
    TEST (touched only for final reported numbers). No patient appears in more
    than one split, even if they have multiple admissions."""
    rng = np.random.default_rng(seed)
    patients = df["subject_id"].unique()
    rng.shuffle(patients)
    n = len(patients)
    n_train = int(n * train_frac)
    n_val = int(n * server_val_frac)
    train_ids = set(patients[:n_train])
    val_ids = set(patients[n_train:n_train + n_val])
    test_ids = set(patients[n_train + n_val:])
    train_df = df[df["subject_id"].isin(train_ids)].reset_index(drop=True)
    val_df = df[df["subject_id"].isin(val_ids)].reset_index(drop=True)
    test_df = df[df["subject_id"].isin(test_ids)].reset_index(drop=True)
    assert train_ids.isdisjoint(val_ids) and train_ids.isdisjoint(test_ids) and val_ids.isdisjoint(test_ids)
    return train_df, val_df, test_df


if __name__ == "__main__":
    df = load_dataset()
    print(df.attrs)
    print(df.shape)
    print(df["label"].value_counts(normalize=True))
    tr, va, te = patient_level_split(df, seed=42)
    print("train/val/test admissions:", len(tr), len(va), len(te))
    print("train/val/test patients:", tr["subject_id"].nunique(), va["subject_id"].nunique(), te["subject_id"].nunique())
