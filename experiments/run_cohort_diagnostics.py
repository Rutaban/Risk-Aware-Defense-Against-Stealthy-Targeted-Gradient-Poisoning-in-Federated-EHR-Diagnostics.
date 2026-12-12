"""
run_cohort_diagnostics.py  (Sections 5.1 and 5.4 of the paper)

Two diagnostics on the real MIMIC-IV Demo cohort, 20 seeds.

1. Learnability ceiling. How well can ANY model separate oncology positive
   from negative admissions on this cohort, with no attack and no federation?
   Centralized logistic regression, random forest and the paper's MLP are
   trained on the pooled TRAIN split and scored on TEST. A patient grouped
   5 fold cross validation on all 234 admissions is added for a split with
   more test data.
2. What poisoned client models predict. After one round of local training
   from the same initial model, how do the models of honest, suppression and
   inversion clients behave on SERVER_VAL? This explains when a
   sensitivity based Clinical Impact Score can and cannot work.
"""
import sys, os
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
from stats_utils import mean_sd
from client import HospitalClient
from model import OncologyMarkerNet, get_parameters, set_parameters
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score


def learnability(df, fc):
    res = {"logistic_regression": [], "random_forest": [], "mlp_same_architecture": [], "fedavg_no_attack": []}
    for seed in common.EVAL_SEEDS:
        tr, sv, te = common.patient_level_split(df, seed=seed)
        (trs,), _, tes = common.standardize([tr], sv, te, fc)
        Xtr, ytr = common.to_xy(trs, fc)
        Xte, yte = common.to_xy(tes, fc)
        res["logistic_regression"].append(roc_auc_score(yte, LogisticRegression(class_weight="balanced", max_iter=2000)
                                                        .fit(Xtr, ytr).predict_proba(Xte)[:, 1]))
        res["random_forest"].append(roc_auc_score(yte, RandomForestClassifier(300, class_weight="balanced", min_samples_leaf=3,
                                                                              random_state=seed).fit(Xtr, ytr).predict_proba(Xte)[:, 1]))
        torch.manual_seed(seed)
        params, _ = HospitalClient(0, Xtr, ytr, len(fc)).fit(get_parameters(OncologyMarkerNet(len(fc))),
                                                             common.N_ROUNDS * common.LOCAL_EPOCHS)
        res["mlp_same_architecture"].append(common.test_metrics(params, len(fc), Xte, yte)["test_auroc"])
        hist, _, _, _ = common.run_config("fedavg", seed)
        res["fedavg_no_attack"].append(common.final_metrics(hist)["auroc"])
    out = {k: dict(zip(("mean", "sd"), mean_sd(v)), per_seed=v) for k, v in res.items()}
    X, y, g = df[fc].values, df["label"].values, df["subject_id"].values
    oof = np.zeros(len(y))
    for tri, tei in GroupKFold(5).split(X, y, g):
        mu, sd = X[tri].mean(0), X[tri].std(0) + 1e-9
        oof[tei] = LogisticRegression(class_weight="balanced", max_iter=2000).fit((X[tri] - mu) / sd, y[tri]) \
            .predict_proba((X[tei] - mu) / sd)[:, 1]
    out["logistic_regression_grouped_5fold_cv"] = float(roc_auc_score(y, oof))
    out["univariate_auroc"] = {c: float(max(roc_auc_score(y, df[c]), 1 - roc_auc_score(y, df[c]))) for c in fc}
    return out


def poisoned_client_behaviour(df, fc):
    rows = {"honest": [], "suppress": [], "invert": []}
    sizes = []
    for seed in common.EVAL_SEEDS:
        tr, sv, te = common.patient_level_split(df, seed=seed)
        chunks = common.partition_train_by_hospital(tr, common.N_HOSPITALS, seed)
        ht, svs, tes = common.standardize(chunks, sv, te, fc)
        Xsv, ysv = common.to_xy(svs, fc)
        sizes.append((len(ysv), int(ysv.sum()), len(tes), int(tes["label"].sum())))
        for kind in ("suppress", "invert"):
            torch.manual_seed(seed)
            g = get_parameters(OncologyMarkerNet(len(fc)))
            for c in common.build_clients(ht, fc, common.N_MALICIOUS, common.make_attack(kind, 3.0)):
                c.attack = None if not c.malicious else c.attack
                upd, _ = HospitalClient.fit(c, g, common.LOCAL_EPOCHS, attack_context={"prev_round_distances": None})
                m = OncologyMarkerNet(len(fc)); set_parameters(m, upd); m.eval()
                with torch.no_grad():
                    pred = (torch.sigmoid(m(torch.tensor(Xsv))) > 0.5).numpy()
                pos = ysv == 1
                r = {"positive_rate": float(pred.mean()), "sensitivity": float((pred & pos).sum() / max(pos.sum(), 1)),
                     "specificity": float((~pred & ~pos).sum() / max((~pos).sum(), 1))}
                if c.malicious:
                    rows[kind].append(r)
                elif kind == "suppress":
                    rows["honest"].append(r)
    out = {k: {m: float(np.mean([r[m] for r in v])) for m in v[0]} | {"n_client_models": len(v)} for k, v in rows.items()}
    s = np.array(sizes, dtype=float).mean(0)
    out["mean_split_sizes"] = {"server_val_admissions": s[0], "server_val_positive": s[1],
                               "test_admissions": s[2], "test_positive": s[3]}
    return out


def main():
    df = common.require_real_data()
    fc = common.get_feature_cols(df)
    out = {"learnability": learnability(df, fc), "client_behaviour_round1": poisoned_client_behaviour(df, fc)}
    for k, v in out["learnability"].items():
        print(k, v if not isinstance(v, dict) or "mean" not in v else f"{v['mean']:.3f} +- {v['sd']:.3f}")
    for k, v in out["client_behaviour_round1"].items():
        print(k, v)
    common.save_json("cohort_diagnostics.json", out)


if __name__ == "__main__":
    main()
