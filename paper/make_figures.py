"""
make_figures.py

Builds the three figures of the paper from the JSON files in ../results.
  fig1_framework.png  methodological framework (one federated round)
  figS1_roc.png       detection ROC curves, both stealth attacks (supplementary)
  fig2_sweep.png      clinical damage against stealth budget
Figures are sized for the Springer LNCS text width (12.2 cm).
"""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
TEXT_W_IN = 12.2 / 2.54
DPI = 600

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "legend.fontsize": 6.3, "mathtext.fontset": "stix", "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42,
})

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
S1, S2, S3, S4, S5 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"  # validated categorical order
HONEST_FILL, MAL_FILL, MAL_EDGE = "#eaf1fb", "#fdece6", "#c2410c"

SERIES = {  # entity -> (label, colour, marker, linestyle); colour follows the entity in every figure
    "fedavg": ("FedAvg, no defense", MUTED, "o", (0, (1, 1.2))),
    "rad_gh": ("RAD, G+H", S1, "s", "-"),
    "rad_full": ("RAD, G+C+H, recall C", S2, "^", "-"),
    "rad_full[two_sided|substitute]": ("RAD, G+C+H, two sided C", S3, "D", "-"),
    "multi_krum": ("Multi Krum", S4, "v", (0, (4, 1.5))),
    "fltrust": ("FLTrust", S5, "P", (0, (4, 1.5))),
}


def load(name):
    with open(os.path.join(R, name)) as f:
        return json.load(f)


def save(fig, name):
    fig.savefig(os.path.join(R, name), dpi=DPI, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------------------
# Figure 1, methodological framework
# ---------------------------------------------------------------------------
def _box(ax, x, y, w, h, text, face="white", edge=INK2, lw=0.7, size=5.9, weight="normal", color=INK, ha="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9", linewidth=lw,
                                edgecolor=edge, facecolor=face, zorder=3))
    tx = x + w / 2 if ha == "center" else x + 1.2
    ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=size, weight=weight, color=color, zorder=4,
            linespacing=1.18)


def _panel(ax, x, y, w, h, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4", linewidth=0.6,
                                edgecolor="#c9c8c2", facecolor="#f6f6f3", zorder=1))
    ax.text(x + 1.4, y + h - 2.1, title, ha="left", va="center", fontsize=6.6, weight="bold", color=INK, zorder=4)


def _arrow(ax, p, q, color=INK2, lw=0.8, style="-|>", ls="-", rad=0.0, z=5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=6, color=color, linewidth=lw,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0, shrinkB=0))


def fig_framework():
    fig = plt.figure(figsize=(TEXT_W_IN, TEXT_W_IN * 0.80))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100); ax.set_ylim(0, 80); ax.axis("off")
    AMBER, AMBER_FILL, GREEN_FILL = "#b37a00", "#fff4dc", "#e9f7f1"

    # ---- panel 1, data ----------------------------------------------------
    _panel(ax, 0.5, 20, 25, 59.5, "1  Data and splits")
    _box(ax, 2, 66, 22, 8.5, "MIMIC-IV Demo v2.2\n99 patients, 234 admissions\n21.8% oncology positive")
    _box(ax, 2, 55.5, 22, 7.5, "Labs from the first 24 h\n9 labs, age, sex")
    ax.text(13, 51.2, "patient level split", ha="center", va="center", fontsize=5.6, color=INK2, style="italic", zorder=4)
    _box(ax, 2, 42.5, 7, 6.5, "TRAIN\n60%", face=HONEST_FILL, edge=S1, size=5.6)
    _box(ax, 9.6, 42.5, 7, 6.5, "SERVER\nVAL 20%", face=GREEN_FILL, edge=S3, size=5.6)
    _box(ax, 17.2, 42.5, 6.8, 6.5, "TEST\n20%", face=AMBER_FILL, edge=AMBER, size=5.6)
    _box(ax, 2, 30.5, 22, 8.5, "TRAIN divided over\n6 hospitals, age stratified\nor Dirichlet label skew")
    key = [(S1, HONEST_FILL, "honest hospital"), (MAL_EDGE, MAL_FILL, "malicious hospital"),
           (S3, GREEN_FILL, "used only by C"), (AMBER, AMBER_FILL, "used only for evaluation")]
    for k, (e, f, t) in enumerate(key):
        yy = 26.2 - k * 1.75
        ax.add_patch(FancyBboxPatch((2.6, yy - 0.6), 2.2, 1.2, boxstyle="round,pad=0,rounding_size=0.3", lw=0.6,
                                    edgecolor=e, facecolor=f, zorder=4))
        ax.text(5.6, yy, t, ha="left", va="center", fontsize=5.2, color=INK2, zorder=4)
    for p, q in [((13, 66), (13, 63)), ((13, 55.5), (13, 52.8)), ((5.5, 42.5), (5.5, 39))]:
        _arrow(ax, p, q)
    _arrow(ax, (24, 34.7), (29, 55.4))

    # ---- panel 2, hospitals ------------------------------------------------
    _panel(ax, 27, 20, 23, 59.5, "2  Hospitals, round t")
    names = ["Hospital 1, honest", "Hospital 2, honest", "Hospital 3, honest", "Hospital 4, honest",
             "Hospital 5, malicious", "Hospital 6, malicious"]
    ys = [68.5, 62.2, 55.9, 49.6, 43.3, 37.0]
    for nm, y in zip(names, ys):
        mal = "malicious" in nm
        _box(ax, 29, y, 19, 5.3, nm + ("\npoisoned local training" if mal else "\nlocal training, 6 epochs"),
             face=MAL_FILL if mal else HONEST_FILL, edge=MAL_EDGE if mal else S1, size=5.4)
        _arrow(ax, (48, y + 2.65), (54, 69.2), color=MAL_EDGE if mal else S1, lw=0.45, z=2)
    _box(ax, 29, 21.5, 19, 13, "attack on each update\nlabels  suppress positives\nor invert all labels\nsize  median + z robust SD\nof last round's published\ndistances (budget z)",
         face=MAL_FILL, edge=MAL_EDGE, size=5.2)
    _arrow(ax, (38.5, 34.5), (38.5, 37), color=MAL_EDGE)

    # ---- panel 3, server ---------------------------------------------------
    _panel(ax, 52, 20, 47.5, 59.5, "3  RAD aggregation server")
    _box(ax, 54, 64, 13.8, 10.5, "G  geometric\n4 distance statistics\nto the round's\ngeometric median", face="#eef4fd", edge=S1, size=5.5)
    _box(ax, 69.2, 64, 14.2, 10.5, "C  clinical impact\nchange of a clinical\nmetric measured on\nSERVER VAL", face=GREEN_FILL, edge=S3, size=5.5)
    _box(ax, 84.8, 64, 13.2, 10.5, "H  history\nmean of the client's\nrisk over the\nlast 5 rounds", face="#fdf0e9", edge=S2, size=5.5)
    _box(ax, 54, 55, 44, 6, "robust z score of each signal within the round (median and MAD)", size=5.6)
    _box(ax, 54, 46, 44, 6.5, "risk  $R_i = \\alpha G_i + \\beta C_i + \\gamma H_i$", size=6.3, weight="bold")
    tiers = [("normal\nweight 1", "#eef4fd", S1), ("down weight\nweight 0.3", AMBER_FILL, AMBER),
             ("quarantine\nweight 0", MAL_FILL, MAL_EDGE), ("reject\nweight 0", "#f9dcd2", MAL_EDGE)]
    for k, (t, f, e) in enumerate(tiers):
        _box(ax, 54 + k * 11.1, 36.3, 10.4, 6.6, t, face=f, edge=e, size=5.3)
    ax.text(76, 44.2, "tier from calibrated thresholds", ha="center", va="center", fontsize=5.4, color=INK2, style="italic", zorder=4)
    _box(ax, 54, 22, 21, 11, "weighted geometric median\nof the updates is the new\nglobal model, sent to all\nhospitals for round t+1", face="white", size=5.4, weight="bold")
    _box(ax, 77, 22, 21, 11, "threshold calibration\nattack free runs on\nseeds 1 to 5, cut points\nat percentiles 70, 90, 97", face="#f1f0ec", size=5.4)
    for xa in (60.9, 76.3, 91.4):
        _arrow(ax, (xa, 64), (xa, 61))
    _arrow(ax, (76, 55), (76, 52.5)); _arrow(ax, (76, 46), (76, 45.4), style="-")
    _arrow(ax, (64.5, 36.3), (64.5, 33)); _arrow(ax, (87.5, 33), (87.5, 36.3), ls=(0, (2, 1.5)))

    # ---- panel 4, audit and evaluation -------------------------------------
    _panel(ax, 0.5, 0.5, 99, 18, "4  Audit trail and evaluation")
    _box(ax, 2, 2, 46, 11.5, "evaluation on TEST only, 20 seeds\nsensitivity, specificity, detection AUROC\nseed level cluster bootstrap intervals",
         face=AMBER_FILL, edge=AMBER, size=5.6)
    _box(ax, 54, 2, 44, 11.5, "hash chained audit block for every round\nupdate hash, $R_i$, tier, versions, previous commitment\nno patient data and no raw updates are stored",
         size=5.6)
    _arrow(ax, (64.5, 22), (64.5, 13.5), lw=0.8)
    _arrow(ax, (54, 10), (43, 21.5), color=MAL_EDGE, lw=0.8, ls=(0, (2.5, 1.5)), rad=0.25, z=6)
    ax.text(49.2, 16.6, "published\ndistances", ha="center", va="center", fontsize=4.9, color=MAL_EDGE, style="italic", zorder=7,
            bbox=dict(facecolor="#f6f6f3", edgecolor="none", pad=0.3))
    save(fig, "fig1_framework.png")


# ---------------------------------------------------------------------------
# Figure 2, ROC curves
# ---------------------------------------------------------------------------
def fig_roc():
    d = load("detection_roc_pr.json")["attacks"]
    names = {"suppress": "(a) Targeted suppression", "invert": "(b) Label inversion"}
    keys = ["rad_gh", "rad_full[recall|substitute]", "rad_full[two_sided|substitute]", "multi_krum", "fltrust"]
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W_IN, TEXT_W_IN * 0.47), sharey=True)
    for ax, att in zip(axes, ["suppress", "invert"]):
        ax.plot([0, 1], [0, 1], color=GRID, lw=0.8, zorder=1)
        for k in keys:
            ent = "rad_full" if k == "rad_full[recall|substitute]" else k
            lab, col, mk, ls = SERIES[ent]
            r = d[att][k]
            ax.plot(r["roc"]["fpr"], r["roc"]["tpr"], color=col, lw=1.1, ls=ls, zorder=3,
                    label=f"{lab}", marker=mk, markevery=0.12, ms=3.2, mfc="white", mew=0.8)
        ax.set_title(names[att], loc="left", color=INK)
        ax.set_xlabel("false positive rate")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.set_aspect("equal")
        ax.grid(color=GRID, lw=0.4); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.spines["left"].set_color(INK2); ax.spines["bottom"].set_color(INK2)
    axes[0].set_ylabel("true positive rate")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.05), handlelength=2.6, columnspacing=1.2)
    fig.subplots_adjust(wspace=0.12)
    save(fig, "figS1_roc.png")


# ---------------------------------------------------------------------------
# Figure 3, clinical damage against stealth budget
# ---------------------------------------------------------------------------
def fig_sweep():
    s = load("sweeps.json")["stealth_budget"]
    clean = load("main_comparison.json")["attacks"]["clean"]["fedavg"]
    zs = [float(z) for z in s["suppress"]]
    panels = [("suppress", "recall", "(a) Targeted suppression", "test sensitivity", clean["recall"]["mean"]),
              ("invert", "specificity", "(b) Label inversion", "test specificity", clean["specificity"]["mean"])]
    keys = ["fedavg", "rad_gh", "rad_full", "rad_full[two_sided|substitute]"]
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W_IN, TEXT_W_IN * 0.40))
    for ax, (att, metric, title, ylab, ref) in zip(axes, panels):
        ax.axhline(ref, color=INK2, lw=0.7, ls=(0, (5, 2)), zorder=1)
        ax.text(0.42, ref, "no attack, FedAvg", va="bottom", ha="left", fontsize=6, color=INK2)
        for k in keys:
            lab, col, mk, ls = SERIES[k]
            m = [s[att][str(z)][k][metric]["mean"] for z in zs]
            ax.plot(zs, m, color=col, lw=1.1, ls=ls, marker=mk, ms=3.4, mfc="white", mew=0.8, label=lab, zorder=3)
        ax.set_title(title, loc="left", color=INK)
        ax.set_xlabel("stealth budget z"); ax.set_ylabel(ylab)
        ax.set_xticks(zs); ax.set_xticklabels([f"{z:g}" for z in zs])
        ax.set_xlim(0.35, 5.15)
        ax.grid(axis="y", color=GRID, lw=0.4); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.spines["left"].set_color(INK2); ax.spines["bottom"].set_color(INK2)
    axes[0].set_ylim(0, 0.16); axes[1].set_ylim(0.4, 1.0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02), handlelength=2.6, columnspacing=1.6)
    fig.subplots_adjust(wspace=0.32)
    save(fig, "fig2_sweep.png")


if __name__ == "__main__":
    fig_framework()
    fig_roc()
    fig_sweep()
