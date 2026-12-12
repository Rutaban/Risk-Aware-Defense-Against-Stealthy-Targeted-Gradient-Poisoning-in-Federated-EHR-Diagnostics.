"""
run_synthetic_check.py  (Section 6.5 of the paper)

Scale check on SYNTHETIC data. The real cohort is too small for any model to
rise clearly above chance, so it cannot show whether a defense protects a
model that works. This script repeats the comparison on the schema-identical
synthetic cohort (2,000 patients, 10 hospitals, 15 rounds, 20 seeds), where
the classifier does learn. Every number it produces is synthetic and is
labeled as a mechanism check in the paper, never as a clinical result.
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
from stats_utils import mean_sd, clustered_auroc

N_HOSP, N_ROUNDS = 10, 15
DEFENSES = ["fedavg", "multi_krum", "fltrust", "rad_gh", "rad_full", "rad_full[two_sided|substitute]"]
KEYS = ["accuracy", "recall", "specificity", "auroc"]


def run(defense, attack_kind, n_mal, z=3.0):
    vals, by_seed = {k: [] for k in KEYS}, {}
    for seed in common.EVAL_SEEDS:
        attack = common.make_attack(attack_kind, z) if attack_kind else None
        hist, _, log, _ = common.run_config(defense, seed, attack=attack, n_malicious=n_mal, data_source="synthetic",
                                            n_hospitals=N_HOSP, n_rounds=N_ROUNDS)
        f = common.final_metrics(hist)
        for k in KEYS:
            vals[k].append(f[k])
        rows = [e for e in log if e["round"] >= 3]
        by_seed[seed] = (np.array([e["malicious"] for e in rows], dtype=int), np.array([e["risk"] for e in rows]))
    res = {k: dict(zip(("mean", "sd"), mean_sd(v))) for k, v in vals.items()}
    if attack_kind and defense != "fedavg":
        res["detection"] = clustered_auroc(by_seed, n_boot=500)
    return res


def main():
    out = {"n_patients": 2000, "n_hospitals": N_HOSP, "n_rounds": N_ROUNDS, "conditions": {}}
    conditions = [("clean", None, 0)] + [(f"{a}_z3_{m}of10", a, m) for a in ("suppress", "invert") for m in (2, 4)]
    for name, attack_kind, n_mal in conditions:
        print(f"\n=== synthetic: {name} ===")
        out["conditions"][name] = {}
        for d in DEFENSES:
            r = run(d, attack_kind, n_mal)
            out["conditions"][name][d] = r
            det = f"  detection AUROC={r['detection']['auroc']:.3f}" if "detection" in r else ""
            print(f"{d:32s} acc={r['accuracy']['mean']:.3f}+-{r['accuracy']['sd']:.3f} sens={r['recall']['mean']:.3f} "
                  f"spec={r['specificity']['mean']:.3f} auroc={r['auroc']['mean']:.3f}{det}", flush=True)
    common.save_json("synthetic_check.json", out)


if __name__ == "__main__":
    main()
