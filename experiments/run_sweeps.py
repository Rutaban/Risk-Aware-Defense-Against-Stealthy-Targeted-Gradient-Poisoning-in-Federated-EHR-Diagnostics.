"""
run_sweeps.py  (Fig. 3 of the paper)

Three sweeps on the real cohort, 20 seeds each, for both stealth attacks.
  1. Stealth budget z from 0.5 to 5.0.
  2. Number of malicious hospitals, 0 to 3 of 6 (z = 3.0).
  3. Partitioning regime, age stratified vs Dirichlet(0.5) label skew (z = 3.0).
Reported per configuration: mean and SD over seeds of sensitivity,
specificity, accuracy, and the share of malicious / honest clients flagged
per round.
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
from stats_utils import mean_sd

DEFENSES = ["fedavg", "rad_gh", "rad_full", "rad_full[two_sided|substitute]"]
KEYS = ["accuracy", "recall", "specificity", "balanced_accuracy", "auroc"]


def summarise(defense, attack_kind, z, n_malicious=common.N_MALICIOUS, **kw):
    vals = {k: [] for k in KEYS + ["flag_mal", "flag_hon"]}
    for seed in common.EVAL_SEEDS:
        attack = common.make_attack(attack_kind, z) if n_malicious > 0 else None
        hist, _, _, _ = common.run_config(defense, seed, attack=attack, n_malicious=n_malicious, **kw)
        f = common.final_metrics(hist)
        for k in KEYS:
            vals[k].append(f[k])
        vals["flag_mal"].append(f["flagged_malicious_per_round"] / max(n_malicious, 1))
        vals["flag_hon"].append(f["flagged_honest_per_round"] / (common.N_HOSPITALS - n_malicious))
    return {k: dict(zip(("mean", "sd"), mean_sd(v)), per_seed=v) for k, v in vals.items()}


def main():
    common.require_real_data()
    out = {"stealth_budget": {}, "malicious_count": {}, "partitioning": {}}
    for attack_kind in ("suppress", "invert"):
        print(f"\n=== {attack_kind}: stealth budget sweep ===")
        out["stealth_budget"][attack_kind] = {}
        for z in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]:
            row = {d: summarise(d, attack_kind, z) for d in DEFENSES}
            out["stealth_budget"][attack_kind][str(z)] = row
            print(f"z={z}: " + " | ".join(f"{d}: sens={r['recall']['mean']:.3f} spec={r['specificity']['mean']:.3f} "
                                          f"flag_mal={r['flag_mal']['mean']:.2f}" for d, r in row.items()), flush=True)
        print(f"\n=== {attack_kind}: malicious count sweep (z=3.0) ===")
        out["malicious_count"][attack_kind] = {}
        for m in [0, 1, 2, 3]:
            row = {d: summarise(d, attack_kind, 3.0, n_malicious=m) for d in DEFENSES}
            out["malicious_count"][attack_kind][str(m)] = row
            print(f"m={m}/6: " + " | ".join(f"{d}: sens={r['recall']['mean']:.3f} spec={r['specificity']['mean']:.3f}" for d, r in row.items()), flush=True)
        print(f"\n=== {attack_kind}: partitioning regime (z=3.0) ===")
        out["partitioning"][attack_kind] = {}
        for strategy in ["age_stratified", "dirichlet"]:
            row = {d: summarise(d, attack_kind, 3.0, partition_strategy=strategy) for d in DEFENSES}
            out["partitioning"][attack_kind][strategy] = row
            print(f"{strategy}: " + " | ".join(f"{d}: sens={r['recall']['mean']:.3f} spec={r['specificity']['mean']:.3f} "
                                                f"flag_mal={r['flag_mal']['mean']:.2f} flag_hon={r['flag_hon']['mean']:.2f}" for d, r in row.items()), flush=True)
    common.save_json("sweeps.json", out)


if __name__ == "__main__":
    main()
