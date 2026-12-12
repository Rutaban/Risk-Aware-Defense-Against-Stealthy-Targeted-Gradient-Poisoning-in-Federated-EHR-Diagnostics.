"""
common.py

Shared simulation loop and protocol constants for every experiment script.
"""
import io
import os
import sys
import contextlib
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "federated"))

from mimic_loader import load_dataset, patient_level_split, FEATURE_COLS as MIMIC_FEATURES
from model import OncologyMarkerNet, get_parameters, set_parameters
from client import HospitalClient
from defense import (geometric_median, fedavg_aggregate, trimmed_mean_aggregate, coordinate_median_aggregate,
                     multi_krum_aggregate, norm_clipping_aggregate, fltrust_aggregate, geometric_evidence,
                     clinical_impact_scores, HistoricalEvidenceStore, compute_risk_scores, mitigation_decision,
                     calibrate_thresholds, DEFAULT_WEIGHTS, GH_WEIGHTS)
from audit import AuditChain, hash_update

# ---------------------------------------------------------------------------
# Protocol constants (Section 5 of the paper)
# ---------------------------------------------------------------------------
EVAL_SEEDS = list(range(42, 62))   # 20 evaluation seeds
CALIB_SEEDS = [1, 2, 3, 4, 5]      # attack-free threshold calibration, disjoint from EVAL_SEEDS
N_HOSPITALS, N_MALICIOUS, N_ROUNDS = 6, 2, 12
LOCAL_EPOCHS = 6
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")

BASELINE_MODES = ("fedavg", "coord_median", "trimmed_mean", "multi_krum", "geometric_only", "norm_clip", "fltrust")
RAD_MODES = ("rad", "rad_no_G", "rad_no_C", "rad_no_H", "clinical_impact_only")

_DATA_CACHE = {}


def load_cohort(data_source: str, seed: int) -> pd.DataFrame:
    """'real' is the fixed MIMIC-IV Demo cohort (loaded once and cached).
    'synthetic' is regenerated for every seed. If the real CSVs are missing,
    load_dataset() falls back to synthetic data and labels it as such; scripts
    that report real-data results call require_real_data() first."""
    if data_source == "real":
        if "real" not in _DATA_CACHE:
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                _DATA_CACHE["real"] = load_dataset()
            print(buf.getvalue().strip())
        return _DATA_CACHE["real"]
    from synthetic_generator import generate_synthetic_mimic_like
    df = generate_synthetic_mimic_like(n_patients=2000, seed=seed)
    df.attrs["source"] = "synthetic"
    return df


def require_real_data():
    df = load_cohort("real", 0)
    if not df.attrs.get("source", "").startswith("real"):
        raise SystemExit("Real MIMIC-IV Demo CSVs not found in data/raw/hosp/. This script reports "
                         "real-data results and will not silently run on the synthetic fallback.")
    return df


def get_feature_cols(df):
    return MIMIC_FEATURES if df.attrs.get("source", "").startswith("real") else \
        [c for c in df.columns if c not in ("subject_id", "hadm_id", "label")]


def dirichlet_label_skew_partition(df, n_hospitals, alpha, seed, min_patients=2, max_tries=1000):
    """Label skew at the PATIENT level: each patient goes whole to one
    hospital. Patients are grouped by whether they have any positive
    admission, and each group is split with Dirichlet(alpha) proportions. The
    draw is repeated until every hospital holds at least `min_patients`
    patients, the usual guard against empty clients under strong skew."""
    rng = np.random.default_rng(seed)
    patient_label = df.groupby("subject_id")["label"].max()
    for _ in range(max_tries):
        hospital_patients = [[] for _ in range(n_hospitals)]
        for label_val in sorted(patient_label.unique()):
            ids = patient_label.index[patient_label == label_val].to_numpy().copy()
            rng.shuffle(ids)
            proportions = rng.dirichlet(alpha=[alpha] * n_hospitals)
            split_points = (np.cumsum(proportions) * len(ids)).astype(int)[:-1]
            for h, part in enumerate(np.split(ids, split_points)):
                hospital_patients[h].extend(part.tolist())
        if min(len(p) for p in hospital_patients) >= min_patients:
            return [df[df["subject_id"].isin(ids)].reset_index(drop=True) for ids in hospital_patients]
    raise RuntimeError("could not draw a Dirichlet partition without an empty hospital")


def partition_train_by_hospital(train_df, n_hospitals, seed, strategy="age_stratified", dirichlet_alpha=0.5):
    """Partition TRAIN across simulated hospitals at the PATIENT level, so one
    patient's admissions never land in two hospitals."""
    if strategy == "dirichlet":
        return dirichlet_label_skew_partition(train_df, n_hospitals, dirichlet_alpha, seed)
    rng = np.random.default_rng(seed)
    patients = train_df.groupby("subject_id")["anchor_age"].mean().sort_values()
    id_splits = np.array_split(patients.index.to_numpy(), n_hospitals)
    chunks = [train_df[train_df["subject_id"].isin(ids)].reset_index(drop=True) for ids in id_splits]
    rng.shuffle(chunks)  # which age band becomes hospital 0, 1, ... (and so which ones are malicious)
    return chunks


def standardize(train_chunks, val_df, test_df, feature_cols):
    """Fit the scaler on pooled TRAIN rows only and apply it to every split."""
    pooled = pd.concat(train_chunks)
    mu = pooled[feature_cols].mean()
    sd = pooled[feature_cols].std().replace(0, 1)

    def scale(d):
        d = d.copy()
        d[feature_cols] = (d[feature_cols] - mu) / sd
        return d

    return [scale(c) for c in train_chunks], scale(val_df), scale(test_df)


def to_xy(df, feature_cols):
    return df[feature_cols].values.astype(np.float32), df["label"].values.astype(np.float32)


def build_clients(train_chunks, feature_cols, n_malicious, attack):
    clients = []
    for i, chunk in enumerate(train_chunks):
        X, y = to_xy(chunk, feature_cols)
        clients.append(HospitalClient(cid=i, X_train=X, y_train=y, n_features=len(feature_cols),
                                      malicious=i < n_malicious, attack=attack))
    return clients


def test_metrics(params, n_features, Xte, yte):
    from sklearn.metrics import roc_auc_score
    gm = OncologyMarkerNet(n_features)
    set_parameters(gm, params)
    gm.eval()
    with torch.no_grad():
        probs = torch.sigmoid(gm(torch.tensor(Xte, dtype=torch.float32))).numpy()
    pred, pos, neg = probs > 0.5, yte == 1, yte == 0
    tp = float((pred & pos).sum())
    recall = tp / max(pos.sum(), 1)
    specificity = float((~pred & neg).sum()) / max(neg.sum(), 1)
    precision = tp / max(pred.sum(), 1)
    return {
        "test_accuracy": float((pred == pos).mean()),
        "test_recall": recall,
        "test_specificity": specificity,
        "test_balanced_accuracy": (recall + specificity) / 2.0,
        "test_precision": precision,
        "test_f1": 2 * precision * recall / max(precision + recall, 1e-9),
        "test_auroc": float(roc_auc_score(yte, probs)) if 0 < pos.sum() < len(yte) else float("nan"),
    }


def run_round_loop(data_source: str, defense_mode: str, n_hospitals: int, n_malicious: int, n_rounds: int,
                   seed: int, attack=None, partition_strategy="age_stratified", dirichlet_alpha=0.5,
                   local_epochs=LOCAL_EPOCHS, weights=None, assumed_malicious_for_baselines=None,
                   calibrated_thresholds=None, cis_metric="recall", cis_mode="substitute", verbose=False):
    """One federated simulation.

    defense_mode: one of BASELINE_MODES or RAD_MODES.
    attack: an attack object from attacks.py, or None for an attack-free run.
    Returns (history, audit chain, risk_log, (Xte, yte, feature_cols)).
    risk_log holds one row per (round, client) with the detector score of the
    active defense and the ground-truth malicious flag."""
    if defense_mode not in BASELINE_MODES + RAD_MODES:
        raise ValueError(f"unknown defense_mode {defense_mode!r}")
    if n_malicious > 0 and attack is None:
        raise ValueError("n_malicious > 0 needs an attack object")
    torch.manual_seed(seed)
    np.random.seed(seed)
    weights = weights or DEFAULT_WEIGHTS

    df = load_cohort(data_source, seed)
    feature_cols = get_feature_cols(df)
    n_features = len(feature_cols)

    train_df, server_val_df, test_df = patient_level_split(df, seed=seed)
    train_chunks = partition_train_by_hospital(train_df, n_hospitals, seed, partition_strategy, dirichlet_alpha)
    hosp_train, server_val_df, test_df = standardize(train_chunks, server_val_df, test_df, feature_cols)
    clients = build_clients(hosp_train, feature_cols, n_malicious, attack)

    Xsv, ysv = to_xy(server_val_df, feature_cols)
    Xsv_t, ysv_t = torch.tensor(Xsv), torch.tensor(ysv)
    Xte, yte = to_xy(test_df, feature_cols)

    global_params = get_parameters(OncologyMarkerNet(n_features))
    shapes = [p.shape for p in global_params]
    server_trainer = (HospitalClient(cid=-1, X_train=Xsv, y_train=ysv, n_features=n_features)
                      if defense_mode == "fltrust" else None)

    audit = AuditChain()
    hist_store = HistoricalEvidenceStore()
    assumed = assumed_malicious_for_baselines if assumed_malicious_for_baselines is not None else n_malicious

    metric_keys = ["test_accuracy", "test_recall", "test_specificity", "test_balanced_accuracy",
                   "test_precision", "test_f1", "test_auroc"]
    history = {k: [] for k in ["round"] + metric_keys + ["rejected_malicious", "rejected_honest",
                                                       "mean_risk_malicious", "mean_risk_honest"]}
    risk_log = []
    prev_round_distances = None
    uses_rad = defense_mode in RAD_MODES

    for rnd in range(1, n_rounds + 1):
        client_updates, client_sizes, client_ids = [], [], []
        attack_ctx = {"prev_round_distances": prev_round_distances}
        for c in clients:
            upd, n = c.fit(global_params, local_epochs, attack_context=attack_ctx)
            client_updates.append(upd)
            client_sizes.append(n)
            client_ids.append(c.cid)

        flat_updates = np.stack([np.concatenate([l.flatten() for l in u]) for u in client_updates]).astype(np.float64)
        ref_median = geometric_median(flat_updates)
        g_raw, geom_details = geometric_evidence(client_updates, ref_median)
        prev_round_distances = geom_details["l2"].tolist()  # published with the audit block
        h_raw = np.array([hist_store.score(cid) for cid in client_ids])
        c_raw = np.zeros(n_hospitals)
        decisions = ["normal"] * n_hospitals

        if defense_mode == "fedavg":
            new_global = fedavg_aggregate(client_updates, client_sizes)
            R = np.zeros(n_hospitals)
        elif defense_mode == "coord_median":
            new_global = coordinate_median_aggregate(client_updates)
            R = g_raw
        elif defense_mode == "trimmed_mean":
            new_global = trimmed_mean_aggregate(client_updates, trim_k=assumed)
            R = g_raw
        elif defense_mode == "multi_krum":
            new_global, selected, R = multi_krum_aggregate(client_updates, assumed_malicious=assumed)
            decisions = ["normal" if i in selected else "reject" for i in range(n_hospitals)]
        elif defense_mode == "geometric_only":
            cutoff = np.percentile(g_raw, 100 * (1 - assumed / n_hospitals)) if assumed else np.inf
            gm_weights = np.where(g_raw <= cutoff, 1.0, 0.0)
            new_global = _unflatten_agg(geometric_median(flat_updates, weights=gm_weights), shapes)
            decisions = ["normal" if w > 0 else "reject" for w in gm_weights]
            R = g_raw
        elif defense_mode == "norm_clip":
            new_global, R = norm_clipping_aggregate(client_updates, global_params, client_sizes)
        elif defense_mode == "fltrust":
            server_update, _ = server_trainer.fit(global_params, local_epochs)
            new_global, trust, cos = fltrust_aggregate(client_updates, global_params, server_update)
            decisions = ["normal" if t > 0 else "reject" for t in trust]
            R = 1.0 - cos
        else:  # RAD family
            use_w = dict(weights)
            if defense_mode == "rad_no_G":
                use_w["alpha"] = 0.0
            elif defense_mode == "rad_no_C":
                use_w["beta"] = 0.0
            elif defense_mode == "rad_no_H":
                use_w["gamma"] = 0.0
            elif defense_mode == "clinical_impact_only":
                use_w = {"alpha": 0.0, "beta": 1.0, "gamma": 0.0}
            if use_w["beta"] != 0.0:
                c_raw = clinical_impact_scores(OncologyMarkerNet, n_features, client_updates, global_params,
                                               Xsv_t, ysv_t, metric=cis_metric, mode=cis_mode)
            R, _, _, _ = compute_risk_scores(g_raw, c_raw, h_raw, weights=use_w)
            decisions, w = zip(*[mitigation_decision(r, n_hospitals, calibrated_thresholds) for r in R])
            new_global = _unflatten_agg(geometric_median(flat_updates, weights=np.array(w)), shapes)

        global_params = [np.asarray(p, dtype=np.float32) for p in new_global]

        records = []
        for i, cid in enumerate(client_ids):
            if uses_rad:
                hist_store.update(cid, float(R[i]))
            risk_log.append({"round": rnd, "client_id": cid, "risk": float(R[i]), "g_raw": float(g_raw[i]),
                             "c_raw": float(c_raw[i]), "malicious": cid < n_malicious})
            uh = hash_update(client_updates[i])
            is_replay, is_conflict = audit.check_replay_and_conflict(rnd, cid, uh)
            records.append({"client_id": cid, "update_hash": uh, "risk_score": float(R[i]),
                            "decision": decisions[i], "is_replay": is_replay, "is_conflict": is_conflict})
        audit.append_round(rnd, records)

        flagged = [d in ("quarantine", "reject") for d in decisions]
        history["round"].append(rnd)
        for k, v in test_metrics(global_params, n_features, Xte, yte).items():
            history[k].append(v)
        history["rejected_malicious"].append(sum(f for cid, f in zip(client_ids, flagged) if cid < n_malicious))
        history["rejected_honest"].append(sum(f for cid, f in zip(client_ids, flagged) if cid >= n_malicious))
        risk_mal = [r for cid, r in zip(client_ids, R) if cid < n_malicious]
        risk_hon = [r for cid, r in zip(client_ids, R) if cid >= n_malicious]
        history["mean_risk_malicious"].append(float(np.mean(risk_mal)) if risk_mal else 0.0)
        history["mean_risk_honest"].append(float(np.mean(risk_hon)) if risk_hon else 0.0)

        if verbose:
            print(f"[{defense_mode}] round {rnd:2d} acc={history['test_accuracy'][-1]:.3f} "
                  f"bal_acc={history['test_balanced_accuracy'][-1]:.3f} "
                  f"flagged(mal={history['rejected_malicious'][-1]},hon={history['rejected_honest'][-1]})")

    return history, audit, risk_log, (Xte, yte, feature_cols)


_CALIB_CACHE = {}


def calibrate_thresholds_for_regime(data_source, n_hospitals, n_rounds, partition_strategy="age_stratified",
                                    dirichlet_alpha=0.5, weights=None, defense_mode="rad", cis_metric="recall",
                                    cis_mode="substitute", calib_seeds=CALIB_SEEDS, percentiles=(70, 90, 97)):
    """Tier thresholds for one configuration. Runs the defense with NO
    attackers on the calibration seeds (disjoint from the evaluation seeds),
    pools every risk score, and takes the 70th/90th/97th percentiles. No
    attack data and no TEST labels are involved."""
    weights = weights or DEFAULT_WEIGHTS
    key = (data_source, n_hospitals, n_rounds, partition_strategy, dirichlet_alpha, tuple(sorted(weights.items())),
           defense_mode, cis_metric, cis_mode, tuple(calib_seeds), tuple(percentiles))
    if key not in _CALIB_CACHE:
        scores = []
        for s in calib_seeds:
            _, _, risk_log, _ = run_round_loop(
                data_source=data_source, defense_mode=defense_mode, n_hospitals=n_hospitals, n_malicious=0,
                n_rounds=n_rounds, seed=s, attack=None, partition_strategy=partition_strategy,
                dirichlet_alpha=dirichlet_alpha, weights=weights, cis_metric=cis_metric, cis_mode=cis_mode)
            scores.extend(r["risk"] for r in risk_log)
        _CALIB_CACHE[key] = calibrate_thresholds(scores, percentiles=percentiles)
    return _CALIB_CACHE[key]


def final_metrics(history, last_k=3):
    """Mean of each test metric over the last `last_k` rounds, plus the mean
    per-round share of malicious / honest clients that were flagged."""
    out = {k.replace("test_", ""): float(np.nanmean(history[k][-last_k:]))
           for k in history if k.startswith("test_")}
    out["flagged_malicious_per_round"] = float(np.mean(history["rejected_malicious"]))
    out["flagged_honest_per_round"] = float(np.mean(history["rejected_honest"]))
    return out


def environment_info():
    import platform, sklearn, matplotlib
    return {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
            "numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__}


def _unflatten_agg(flat, shapes):
    out, idx = [], 0
    for shape in shapes:
        n = int(np.prod(shape))
        out.append(flat[idx:idx + n].reshape(shape))
        idx += n
    return out


# ---------------------------------------------------------------------------
# Named attack and defense configurations used by the experiment scripts
# ---------------------------------------------------------------------------
def make_attack(kind: str, z: float = 3.0):
    """kind: 'suppress' (targeted, stealth budget z), 'invert' (untargeted
    label inversion, stealth budget z), 'loud' (suppression boosted x25) or
    'sign_flip' (honest training, negated update)."""
    from attacks import StealthyClinicalAttack, FixedScaleAttack, SignFlipAttack
    if kind == "suppress":
        return StealthyClinicalAttack(stealth_budget_z=z, flip_mode="suppress")
    if kind == "invert":
        return StealthyClinicalAttack(stealth_budget_z=z, flip_mode="invert")
    if kind == "loud":
        return FixedScaleAttack(scale_factor=25.0, flip_mode="suppress")
    if kind == "sign_flip":
        return SignFlipAttack(scale=1.0)
    raise ValueError(f"unknown attack kind {kind!r}")


def _rad(mode="rad", weights=None, cis=("recall", "substitute")):
    return {"mode": mode, "weights": weights or DEFAULT_WEIGHTS, "cis_metric": cis[0], "cis_mode": cis[1]}


DEFENSES = {
    # baselines (told the true number of attackers, f = 2, where they need it)
    "fedavg": {"mode": "fedavg"},
    "coord_median": {"mode": "coord_median"},
    "trimmed_mean": {"mode": "trimmed_mean"},
    "multi_krum": {"mode": "multi_krum"},
    "geomed": {"mode": "geometric_only", "assumed": 0},  # plain geometric median (RFA)
    "norm_clip": {"mode": "norm_clip"},
    "fltrust": {"mode": "fltrust"},
    # RAD and its ablations
    "g_only": {"mode": "geometric_only"},                 # reject the f clients with the highest G
    "c_only": _rad("clinical_impact_only"),
    "rad_gc": _rad("rad_no_H"),
    "rad_ch": _rad("rad_no_G"),
    "rad_gh": _rad("rad", GH_WEIGHTS),
    "rad_full": _rad("rad"),                              # C as submitted: recall, substitution
}
for _metric in ("recall", "two_sided", "balanced_accuracy", "auroc"):
    for _mode in ("substitute", "marginal"):
        DEFENSES[f"rad_full[{_metric}|{_mode}]"] = _rad("rad", cis=(_metric, _mode))


def run_config(defense: str, seed: int, attack=None, n_malicious=N_MALICIOUS, data_source="real",
               n_hospitals=N_HOSPITALS, n_rounds=N_ROUNDS, partition_strategy="age_stratified", dirichlet_alpha=0.5):
    """Run one named defense on one seed. RAD variants get tier thresholds
    calibrated for exactly their configuration and partitioning regime."""
    cfg = DEFENSES[defense]
    kw = dict(data_source=data_source, defense_mode=cfg["mode"], n_hospitals=n_hospitals,
              n_malicious=n_malicious if attack is not None else 0, n_rounds=n_rounds, seed=seed, attack=attack,
              partition_strategy=partition_strategy, dirichlet_alpha=dirichlet_alpha,
              assumed_malicious_for_baselines=cfg.get("assumed", N_MALICIOUS))
    if cfg["mode"] in RAD_MODES:
        kw.update(weights=cfg["weights"], cis_metric=cfg["cis_metric"], cis_mode=cfg["cis_mode"])
        kw["calibrated_thresholds"] = calibrate_thresholds_for_regime(
            data_source, n_hospitals, n_rounds, partition_strategy, dirichlet_alpha, weights=cfg["weights"],
            defense_mode=cfg["mode"], cis_metric=cfg["cis_metric"], cis_mode=cfg["cis_mode"])
    return run_round_loop(**kw)


def save_json(name, payload):
    import json
    os.makedirs(RESULTS_DIR, exist_ok=True)
    payload = dict(payload, environment=environment_info(), eval_seeds=EVAL_SEEDS, calibration_seeds=CALIB_SEEDS)
    with open(os.path.join(RESULTS_DIR, name), "w") as f:
        json.dump(payload, f, indent=1)
    print(f"[saved] results/{name}")
