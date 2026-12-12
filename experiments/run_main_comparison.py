"""
run_main_comparison.py  (Table 2 of the paper)

Utility of the global model under four attacks and no attack, for seven
baseline aggregators and three RAD configurations, on the real MIMIC-IV Demo
cohort. 6 hospitals, 2 malicious, 12 rounds, 20 seeds. Every method runs on
the same seeds, so comparisons against undefended FedAvg are paired.
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
from stats_utils import mean_sd, paired_comparison, holm_adjust

ATTACKS = {"clean": None, "suppress_z3": ("suppress", 3.0), "invert_z3": ("invert", 3.0),
           "loud_x25": ("loud", None), "sign_flip": ("sign_flip", None)}
DEFENSE_ORDER = ["fedavg", "coord_median", "trimmed_mean", "multi_krum", "geomed", "norm_clip", "fltrust",
                 "rad_gh", "rad_full", "rad_full[two_sided|substitute]"]
METRICS = ["accuracy", "balanced_accuracy", "recall", "specificity", "precision", "f1", "auroc"]


def main():
    df = common.require_real_data()
    out = {"cohort": {"admissions": int(len(df)), "patients": int(df["subject_id"].nunique()),
                      "positive_rate": float(df["label"].mean())}, "attacks": {}}
    for attack_name, spec in ATTACKS.items():
        print(f"\n=== attack: {attack_name} ===")
        block = {}
        for d in DEFENSE_ORDER:
            per_seed = {m: [] for m in METRICS + ["flagged_malicious_per_round", "flagged_honest_per_round"]}
            audits_ok = True
            for seed in common.EVAL_SEEDS:
                attack = common.make_attack(spec[0], spec[1]) if spec else None
                hist, audit, _, _ = common.run_config(d, seed, attack=attack)
                audits_ok &= audit.verify()
                for k, v in common.final_metrics(hist).items():
                    per_seed[k].append(v)
            block[d] = {"per_seed": per_seed, "audit_valid_all_seeds": bool(audits_ok),
                        **{m: dict(zip(("mean", "sd"), mean_sd(per_seed[m]))) for m in METRICS}}
            print(f"{d:32s} " + "  ".join(f"{m[:4]}={block[d][m]['mean']:.3f}+-{block[d][m]['sd']:.3f}" for m in METRICS))
        # paired comparison of every defense with undefended FedAvg under the same attack
        for m in ("accuracy", "balanced_accuracy", "recall", "specificity"):
            others = [d for d in DEFENSE_ORDER if d != "fedavg"]
            comps = [paired_comparison(block[d]["per_seed"][m], block["fedavg"]["per_seed"][m]) for d in others]
            for d, c, p_adj in zip(others, comps, holm_adjust([c["wilcoxon_p"] for c in comps])):
                block[d].setdefault("vs_fedavg", {})[m] = dict(c, wilcoxon_p_holm=p_adj)
        out["attacks"][attack_name] = block
    # test-set composition, for the majority-class reference
    maj = []
    for seed in common.EVAL_SEEDS:
        _, _, _, (Xte, yte, _) = common.run_config("fedavg", seed)
        maj.append(float(1 - yte.mean()))
    out["majority_class_accuracy"] = dict(zip(("mean", "sd"), mean_sd(maj)))
    print("majority-class accuracy on TEST:", out["majority_class_accuracy"])
    common.save_json("main_comparison.json", out)


if __name__ == "__main__":
    main()
