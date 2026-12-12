"""
build_numbers.py

Collects every number quoted in the paper from ../results/*.json into
numbers.json. build_paper.js fills {{key}} placeholders from that file and
stops if a key is missing, so no figure in the text is typed by hand.
"""
import json
import os

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "numbers.json")


def load(n):
    with open(os.path.join(R, n)) as f:
        return json.load(f)


def f3(x):
    return f"{x:.3f}"


def f2(x):
    return f"{x:.2f}"


def ci(c):
    return f"{c[0]:.3f} to {c[1]:.3f}"


N = {}
main = load("main_comparison.json")
det = load("detection_roc_pr.json")
sw = load("sweeps.json")
syn = load("synthetic_check.json")
aud = load("audit_security.json")
diag = load("cohort_diagnostics.json")
wts = load("risk_weight_search.json")

# cohort and environment
N["n_adm"] = str(main["cohort"]["admissions"]); N["n_pat"] = str(main["cohort"]["patients"])
N["pos_rate"] = f"{100 * main['cohort']['positive_rate']:.1f}"
N["n_seeds"] = str(len(main["eval_seeds"]))
N["majority_acc"] = f3(main["majority_class_accuracy"]["mean"])
env = main["environment"]
N["env"] = f"Python {env['python']}, PyTorch {env['torch']}, NumPy {env['numpy']}, pandas {env['pandas']}, scikit-learn {env['scikit_learn']}"
ms = diag["client_behaviour_round1"]["mean_split_sizes"]
N["sv_adm"] = f"{ms['server_val_admissions']:.1f}"; N["sv_pos"] = f"{ms['server_val_positive']:.1f}"
N["te_adm"] = f"{ms['test_admissions']:.1f}"; N["te_pos"] = f"{ms['test_positive']:.1f}"
N["recall_step"] = f2(1 / ms["server_val_positive"])

# learnability
L = diag["learnability"]
for k, short in [("logistic_regression", "lr"), ("random_forest", "rf"), ("mlp_same_architecture", "mlp"), ("fedavg_no_attack", "fedavg")]:
    N[f"learn_{short}"] = f"{f3(L[k]['mean'])} ± {f3(L[k]['sd'])}"
N["learn_cv"] = f3(L["logistic_regression_grouped_5fold_cv"])
N["best_univariate"] = f2(max(L["univariate_auroc"].values()))

# client behaviour after one round
B = diag["client_behaviour_round1"]
for k in ("honest", "suppress", "invert"):
    N[f"cb_{k}_pos"] = f3(B[k]["positive_rate"]); N[f"cb_{k}_sens"] = f3(B[k]["sensitivity"]); N[f"cb_{k}_spec"] = f3(B[k]["specificity"])

# main comparison, means quoted in text
A = main["attacks"]
def m(att, d, k):
    return A[att][d][k]["mean"]
for d, short in [("fedavg", "fa"), ("rad_gh", "gh"), ("rad_full", "rf"), ("rad_full[two_sided|substitute]", "ts"),
                 ("multi_krum", "mk"), ("fltrust", "ft"), ("geomed", "gm"), ("coord_median", "cm"), ("norm_clip", "nc")]:
    N[f"clean_sens_{short}"] = f3(m("clean", d, "recall")); N[f"clean_spec_{short}"] = f3(m("clean", d, "specificity"))
    N[f"sup_sens_{short}"] = f3(m("suppress_z3", d, "recall")); N[f"sup_spec_{short}"] = f3(m("suppress_z3", d, "specificity"))
    N[f"inv_spec_{short}"] = f3(m("invert_z3", d, "specificity")); N[f"inv_sens_{short}"] = f3(m("invert_z3", d, "recall"))
    N[f"loud_sens_{short}"] = f3(m("loud_x25", d, "recall"))
    N[f"sf_spec_{short}"] = f3(m("sign_flip", d, "specificity"))
    N[f"clean_auc_{short}"] = f3(m("clean", d, "auroc"))
c = A["invert_z3"]["rad_gh"]["vs_fedavg"]["specificity"]
N["inv_gh_diff"] = f3(c["mean_diff"]); N["inv_gh_diff_ci"] = ci(c["ci95"]); N["inv_gh_p"] = "< 0.001" if c["wilcoxon_p_holm"] < 0.001 else f"= {c['wilcoxon_p_holm']:.3f}"
c = A["suppress_z3"]["rad_gh"]["vs_fedavg"]["recall"]
N["sup_gh_diff"] = f3(c["mean_diff"]); N["sup_gh_diff_ci"] = ci(c["ci95"]); N["sup_gh_p"] = "< 0.001" if c["wilcoxon_p_holm"] < 0.001 else f"= {c['wilcoxon_p_holm']:.3f}"

# significance stars for Table 2 (Holm adjusted Wilcoxon p < 0.05 against FedAvg)
for att, a, met in (("suppress_z3", "sup", "recall"), ("invert_z3", "inv", "specificity"), ("loud_x25", "loud", "recall"), ("sign_flip", "sf", "specificity")):
    for d, short in [("rad_gh", "gh"), ("rad_full", "rf"), ("rad_full[two_sided|substitute]", "ts"), ("multi_krum", "mk"), ("fltrust", "ft"),
                     ("geomed", "gm"), ("coord_median", "cm"), ("norm_clip", "nc")]:
        N[f"star_{a}_{short}"] = "*" if A[att][d]["vs_fedavg"][met]["wilcoxon_p_holm"] < 0.05 else ""
    N[f"star_{a}_fa"] = ""
N["sf_nc_p"] = f"{A['sign_flip']['norm_clip']['vs_fedavg']['specificity']['wilcoxon_p_holm']:.3f}"
N["inv_spec_gm_plain"] = f3(A["invert_z3"]["geomed"]["specificity"]["mean"])

# detection
D = det["attacks"]
for d, short in [("multi_krum", "mk"), ("fltrust", "ft"), ("norm_clip", "nc"), ("g_only", "g"), ("c_only", "c"), ("rad_gc", "gc"),
                 ("rad_ch", "ch"), ("rad_gh", "gh"), ("rad_full[recall|substitute]", "rf"), ("rad_full[two_sided|substitute]", "ts")]:
    for att, a in (("suppress", "sup"), ("invert", "inv")):
        r = D[att][d]
        N[f"auc_{a}_{short}"] = f3(r["auroc"]); N[f"auc_{a}_{short}_ci"] = ci(r["auroc_ci95"])
        N[f"flag_{a}_{short}"] = f2(r["flagged_malicious_rate"]["mean"]); N[f"fp_{a}_{short}"] = f2(r["flagged_honest_rate"]["mean"])
        N[f"perrun_{a}_{short}"] = f"{f3(r['per_run_auroc']['mean'])} ± {f3(r['per_run_auroc']['sd'])}"
r0 = D["suppress"]["rad_gh"]
N["det_obs"] = f"{r0['n_observations']:,}"; N["det_mal"] = f"{int(round(r0['base_rate'] * r0['n_observations'])):,}"
N["det_runs"] = str(r0["per_run_auroc"]["n_runs"] * 1)
for att, a in (("suppress", "sup"), ("invert", "inv")):
    for d, short in [("rad_full[recall|substitute]", "rf"), ("rad_full[two_sided|substitute]", "ts"), ("g_only", "g"), ("fltrust", "ft"), ("multi_krum", "mk")]:
        x = D[att][d]["difference_vs_rad_gh"]
        N[f"dgh_{a}_{short}"] = f3(abs(x["diff"])); N[f"dgh_{a}_{short}_ci"] = f"{x['ci95'][0]:+.3f} to {x['ci95'][1]:+.3f}"
    for v in ("recall", "two_sided", "balanced_accuracy", "auroc"):
        for mode in ("substitute", "marginal"):
            r = D[att][f"rad_full[{v}|{mode}]"]
            N[f"cv_{a}_{v}_{mode}_c"] = f3(r["c_alone_auroc"]); N[f"cv_{a}_{v}_{mode}_r"] = f3(r["auroc"])
    N[f"auc_{a}_c_raw"] = f3(D[att]["c_only"]["c_alone_auroc"])
    z = D[att]["rad_gh"]["auroc_by_z"]
    N[f"gh_auc_{a}_z05"] = f3(z["0.5"]); N[f"gh_auc_{a}_z3"] = f3(z["3.0"])

# sweeps
S = sw["stealth_budget"]
for att, a, met in (("suppress", "sup", "recall"), ("invert", "inv", "specificity")):
    for z in ("0.5", "3.0", "5.0"):
        for d, short in (("fedavg", "fa"), ("rad_gh", "gh"), ("rad_full", "rf"), ("rad_full[two_sided|substitute]", "ts")):
            N[f"sw_{a}_{short}_{z.replace('.', '')}"] = f3(S[att][z][d][met]["mean"])
            N[f"swflag_{a}_{short}_{z.replace('.', '')}"] = f2(S[att][z][d]["flag_mal"]["mean"])
MC = sw["malicious_count"]
N["m3_inv_spec_fa"] = f3(MC["invert"]["3"]["fedavg"]["specificity"]["mean"]); N["m3_inv_spec_gh"] = f3(MC["invert"]["3"]["rad_gh"]["specificity"]["mean"])
N["m3_inv_spec_rf"] = f3(MC["invert"]["3"]["rad_full"]["specificity"]["mean"]); N["m3_inv_spec_ts"] = f3(MC["invert"]["3"]["rad_full[two_sided|substitute]"]["specificity"]["mean"])
N["m1_inv_spec_fa"] = f3(MC["invert"]["1"]["fedavg"]["specificity"]["mean"]); N["m1_inv_spec_gh"] = f3(MC["invert"]["1"]["rad_gh"]["specificity"]["mean"])
P = sw["partitioning"]
N["dir_inv_spec_fa"] = f3(P["invert"]["dirichlet"]["fedavg"]["specificity"]["mean"]); N["dir_inv_spec_gh"] = f3(P["invert"]["dirichlet"]["rad_gh"]["specificity"]["mean"])
N["dir_inv_spec_ts"] = f3(P["invert"]["dirichlet"]["rad_full[two_sided|substitute]"]["specificity"]["mean"])
N["fp_inv_gh_z3"] = f2(P["invert"]["age_stratified"]["rad_gh"]["flag_hon"]["mean"])
N["dir_inv_fp_rf"] = f2(P["invert"]["dirichlet"]["rad_full"]["flag_hon"]["mean"]); N["dir_sup_fp_ts"] = f2(P["suppress"]["dirichlet"]["rad_full[two_sided|substitute]"]["flag_hon"]["mean"])

# synthetic
C = syn["conditions"]
for cond, a in (("suppress_z3_4of10", "sup4"), ("invert_z3_4of10", "inv4"), ("suppress_z3_2of10", "sup2"), ("invert_z3_2of10", "inv2"), ("clean", "clean")):
    for d, short in (("fedavg", "fa"), ("multi_krum", "mk"), ("fltrust", "ft"), ("rad_gh", "gh"), ("rad_full", "rf"), ("rad_full[two_sided|substitute]", "ts")):
        r = C[cond][d]
        N[f"syn_{a}_{short}_sens"] = f3(r["recall"]["mean"]); N[f"syn_{a}_{short}_spec"] = f3(r["specificity"]["mean"])
        N[f"syn_{a}_{short}_acc"] = f"{f3(r['accuracy']['mean'])} ± {f3(r['accuracy']['sd'])}"
        if "detection" in r:
            N[f"syn_{a}_{short}_det"] = f3(r["detection"]["auroc"])

# weight grid
aucs = [min(c["suppress"]["auroc"], c["invert"]["auroc"]) for c in wts["candidates"] if c["weights"]["alpha"] > 0 and (c["weights"]["beta"] > 0 or c["weights"]["gamma"] > 0)]
allauc = [c[a]["auroc"] for c in wts["candidates"] if c["weights"]["alpha"] > 0 and (c["weights"]["beta"] > 0 or c["weights"]["gamma"] > 0) for a in ("suppress", "invert")]
N["wgrid_lo"] = f3(min(allauc)); N["wgrid_hi"] = f3(max(allauc))
N["wgrid_n"] = str(len(wts["candidates"]))

# audit
o = aud["overhead"]
N["aud_hash"] = f"{o['median_hash_time_us_per_round']:.1f}"; N["aud_append"] = f"{o['median_append_time_us_per_round']:.1f}"
N["aud_verify"] = f"{o['median_verify_time_ms_full_chain']:.2f}"; N["aud_bytes"] = f"{o['storage_bytes_per_round']:,.0f}"
N["n_params"] = str(o["model_parameters"])
N["platform"] = aud["environment"]["platform"]

with open(OUT, "w") as f:
    json.dump(N, f, indent=1, ensure_ascii=False)
print(f"wrote {len(N)} numbers to numbers.json")
