"""
tune_risk_weights.py  (Section 5 of the paper, weight selection)

Grid of (alpha, beta, gamma) candidates evaluated on the SYNTHETIC cohort
only (never on real TEST data). For each candidate it reports the pooled
detection AUROC and the tier-level detection and false-positive rates under
both stealth attacks at z = 2.5.

Finding, reported in the paper: the grid does not single out one triple. The
candidates are close on the synthetic cohort and the ranking flips between
the two attacks, so no weights were selected from it. The balanced triple
(0.4, 0.4, 0.2) and its C-free counterpart (0.4, 0, 0.2) were fixed before
any real-data evaluation as design choices, and the real-data ablation
(run_detection_metrics.py) reports what each signal contributes.
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
from sklearn.metrics import roc_auc_score

CANDIDATES = [
    {"alpha": 1.0, "beta": 0.0, "gamma": 0.0},
    {"alpha": 0.0, "beta": 1.0, "gamma": 0.0},
    {"alpha": 0.5, "beta": 0.5, "gamma": 0.0},
    {"alpha": 0.4, "beta": 0.4, "gamma": 0.2},
    {"alpha": 0.4, "beta": 0.0, "gamma": 0.2},
    {"alpha": 0.3, "beta": 0.3, "gamma": 0.4},
    {"alpha": 0.6, "beta": 0.3, "gamma": 0.1},
    {"alpha": 0.3, "beta": 0.6, "gamma": 0.1},
]
SEEDS = [101, 102, 103, 104, 105]   # tuning seeds, disjoint from calibration and evaluation seeds
N_HOSP, N_MAL, N_ROUNDS, Z = 10, 2, 12, 2.5


def evaluate(weights, attack_kind):
    thr = common.calibrate_thresholds_for_regime("synthetic", N_HOSP, N_ROUNDS, weights=weights)
    y, r, det, fp = [], [], [], []
    for seed in SEEDS:
        hist, _, log, _ = common.run_round_loop("synthetic", "rad", N_HOSP, N_MAL, N_ROUNDS, seed,
                                                attack=common.make_attack(attack_kind, Z), weights=weights,
                                                calibrated_thresholds=thr)
        y += [e["malicious"] for e in log if e["round"] >= 3]
        r += [e["risk"] for e in log if e["round"] >= 3]
        det.append(np.mean(hist["rejected_malicious"]) / N_MAL)
        fp.append(np.mean(hist["rejected_honest"]) / (N_HOSP - N_MAL))
    return {"auroc": float(roc_auc_score(y, r)), "detect": float(np.mean(det)), "honest_fp": float(np.mean(fp))}


def main():
    rows = []
    for w in CANDIDATES:
        row = {"weights": w, **{a: evaluate(w, a) for a in ("suppress", "invert")}}
        rows.append(row)
        print(f"alpha={w['alpha']:.1f} beta={w['beta']:.1f} gamma={w['gamma']:.1f}  " + "  ".join(
            f"{a}: AUROC={row[a]['auroc']:.3f} detect={row[a]['detect']:.2f} fp={row[a]['honest_fp']:.2f}" for a in ("suppress", "invert")),
            flush=True)
    common.save_json("risk_weight_search.json", {"candidates": rows, "tuning_seeds": SEEDS, "stealth_budget_z": Z,
                                                 "selection": "none, weights fixed a priori (see module docstring)"})


if __name__ == "__main__":
    main()
