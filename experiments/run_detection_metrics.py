"""
run_detection_metrics.py  (Tables 3 and 4, Fig. 2 of the paper)

How well does each detector score separate malicious from honest updates?

For both stealth attacks (suppression and inversion), six stealth budgets
(z = 0.5 ... 3.0) and 20 seeds, every detector runs in closed loop with its
own defense. Scores from round 3 onward are pooled (the first two rounds have
no history and the attacker has no published distances to calibrate against).

Observations that share a seed are correlated, so every interval is a
seed-level cluster bootstrap (stats_utils.py). The per-run AUROC (one value
per simulation) is reported as well.
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
from stats_utils import clustered_auroc, clustered_auroc_difference, mean_sd
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve

ZS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
FIRST_ROUND = 3
CIS_VARIANTS = [f"rad_full[{m}|{mode}]" for m in ("recall", "two_sided", "balanced_accuracy", "auroc")
                for mode in ("substitute", "marginal")]
DETECTORS = ["multi_krum", "fltrust", "norm_clip", "g_only", "c_only", "rad_gc", "rad_ch", "rad_gh"] + CIS_VARIANTS
CURVES = ["multi_krum", "fltrust", "rad_gh", "rad_full[recall|substitute]", "rad_full[two_sided|substitute]"]
VS_GH = ["g_only", "rad_full[recall|substitute]", "rad_full[two_sided|substitute]", "multi_krum", "fltrust"]


def collect(detector, attack_kind):
    by_seed, by_seed_c, per_run_auc, by_z = {}, {}, [], {z: ([], []) for z in ZS}
    det_rate, fp_rate = [], []
    for seed in common.EVAL_SEEDS:
        ys, rs, cs = [], [], []
        for z in ZS:
            hist, _, log, _ = common.run_config(detector, seed, attack=common.make_attack(attack_kind, z))
            rows = [e for e in log if e["round"] >= FIRST_ROUND]
            y = np.array([e["malicious"] for e in rows], dtype=int)
            r = np.array([e["risk"] for e in rows])
            ys.append(y); rs.append(r); cs.append(np.array([e["c_raw"] for e in rows]))
            by_z[z][0].append(y); by_z[z][1].append(r)
            per_run_auc.append(roc_auc_score(y, r))
            det_rate.append(np.mean(hist["rejected_malicious"]) / common.N_MALICIOUS)
            fp_rate.append(np.mean(hist["rejected_honest"]) / (common.N_HOSPITALS - common.N_MALICIOUS))
        by_seed[seed] = (np.concatenate(ys), np.concatenate(rs))
        by_seed_c[seed] = (np.concatenate(ys), np.concatenate(cs))
    return by_seed, by_seed_c, per_run_auc, by_z, det_rate, fp_rate


def main():
    common.require_real_data()
    out = {"stealth_budgets": ZS, "first_round_pooled": FIRST_ROUND, "attacks": {}}
    for attack_kind in ("suppress", "invert"):
        print(f"\n=== attack: {attack_kind} ===")
        block, pooled = {}, {}
        for d in DETECTORS:
            by_seed, by_seed_c, per_run, by_z, det, fp = collect(d, attack_kind)
            pooled[d] = by_seed
            res = clustered_auroc(by_seed)
            res["per_run_auroc"] = dict(zip(("mean", "sd"), mean_sd(per_run)), n_runs=len(per_run))
            res["auroc_by_z"] = {str(z): float(roc_auc_score(np.concatenate(v[0]), np.concatenate(v[1]))) for z, v in by_z.items()}
            res["flagged_malicious_rate"] = dict(zip(("mean", "sd"), mean_sd(det)))
            res["flagged_honest_rate"] = dict(zip(("mean", "sd"), mean_sd(fp)))
            if d in CIS_VARIANTS or d == "c_only":
                yc = np.concatenate([by_seed_c[s][0] for s in by_seed_c]); cc = np.concatenate([by_seed_c[s][1] for s in by_seed_c])
                res["c_alone_auroc"] = float(roc_auc_score(yc, cc))
            if d in CURVES:
                y = np.concatenate([by_seed[s][0] for s in by_seed]); r = np.concatenate([by_seed[s][1] for s in by_seed])
                fpr, tpr, _ = roc_curve(y, r); prec, rec, _ = precision_recall_curve(y, r)
                keep = np.unique(np.linspace(0, len(fpr) - 1, 300).astype(int)); keep_pr = np.unique(np.linspace(0, len(prec) - 1, 300).astype(int))
                res["roc"] = {"fpr": fpr[keep].tolist(), "tpr": tpr[keep].tolist()}
                res["pr"] = {"precision": prec[keep_pr].tolist(), "recall": rec[keep_pr].tolist()}
            block[d] = res
            print(f"{d:36s} AUROC={res['auroc']:.3f} [{res['auroc_ci95'][0]:.3f}, {res['auroc_ci95'][1]:.3f}]  "
                  f"per-run={res['per_run_auroc']['mean']:.3f}+-{res['per_run_auroc']['sd']:.3f}  AUPRC={res['auprc']:.3f}  "
                  f"flag(mal)={res['flagged_malicious_rate']['mean']:.2f} flag(hon)={res['flagged_honest_rate']['mean']:.2f}"
                  + (f"  C alone={res['c_alone_auroc']:.3f}" if "c_alone_auroc" in res else ""), flush=True)
        for d in VS_GH:
            block[d]["difference_vs_rad_gh"] = clustered_auroc_difference(pooled[d], pooled["rad_gh"])
            diff = block[d]["difference_vs_rad_gh"]
            print(f"   AUROC({d}) - AUROC(rad_gh) = {diff['diff']:+.3f} [{diff['ci95'][0]:+.3f}, {diff['ci95'][1]:+.3f}]")
        out["attacks"][attack_kind] = block
    common.save_json("detection_roc_pr.json", out)


if __name__ == "__main__":
    main()
