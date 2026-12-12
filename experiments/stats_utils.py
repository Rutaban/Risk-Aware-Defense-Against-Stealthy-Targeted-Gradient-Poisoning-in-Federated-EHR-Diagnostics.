"""
stats_utils.py

Statistics that respect how the observations were generated.

A simulation seed fixes the patient split, the hospital partition and the
model initialisation, so everything produced under one seed is correlated:
the 12 rounds of a run, the 6 clients of a round, and the runs of one seed at
different attack budgets. The independent unit is therefore the SEED. All
intervals below resample whole seeds (a cluster bootstrap), never single
(round, client) rows.
"""
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score

N_BOOT = 2000
BOOT_SEED = 20261114


def mean_sd(x):
    x = np.asarray(x, dtype=float)
    return float(np.mean(x)), float(np.std(x, ddof=1)) if len(x) > 1 else 0.0


def bootstrap_ci_mean(x, n_boot=10000, seed=BOOT_SEED):
    """Percentile 95% CI of the mean of per-seed values."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_comparison(a, b):
    """a, b: per-seed values of two methods run on the SAME seeds.
    Returns the mean difference a - b, its bootstrap 95% CI and the two-sided
    Wilcoxon signed-rank p value."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    lo, hi = bootstrap_ci_mean(d)
    p = 1.0 if np.allclose(d, 0) else float(stats.wilcoxon(d, zero_method="wilcox").pvalue)
    return {"mean_diff": float(d.mean()), "ci95": [lo, hi], "wilcoxon_p": p}


def holm_adjust(pvals):
    """Holm step-down adjustment for a family of p values."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj.tolist()


def _pool(by_seed, seeds):
    y = np.concatenate([by_seed[s][0] for s in seeds])
    r = np.concatenate([by_seed[s][1] for s in seeds])
    return y, r


def clustered_auroc(by_seed, n_boot=N_BOOT, seed=BOOT_SEED):
    """by_seed: {seed: (labels, scores)} with every observation of that seed.
    Returns the pooled AUROC and AUPRC with seed-level cluster bootstrap 95%
    CIs."""
    seeds = sorted(by_seed)
    y, r = _pool(by_seed, seeds)
    rng = np.random.default_rng(seed)
    au, ap = [], []
    for _ in range(n_boot):
        yb, rb = _pool(by_seed, rng.choice(seeds, size=len(seeds), replace=True))
        au.append(roc_auc_score(yb, rb))
        ap.append(average_precision_score(yb, rb))
    return {"auroc": float(roc_auc_score(y, r)), "auroc_ci95": [float(np.percentile(au, 2.5)), float(np.percentile(au, 97.5))],
            "auprc": float(average_precision_score(y, r)), "auprc_ci95": [float(np.percentile(ap, 2.5)), float(np.percentile(ap, 97.5))],
            "base_rate": float(np.mean(y)), "n_observations": int(len(y)), "n_clusters": len(seeds)}


def clustered_auroc_difference(by_seed_a, by_seed_b, n_boot=N_BOOT, seed=BOOT_SEED):
    """Pooled AUROC(a) - AUROC(b) with a paired seed-level cluster bootstrap:
    the same resampled seeds are used for both detectors."""
    seeds = sorted(by_seed_a)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        pick = rng.choice(seeds, size=len(seeds), replace=True)
        diffs.append(roc_auc_score(*_pool(by_seed_a, pick)) - roc_auc_score(*_pool(by_seed_b, pick)))
    point = roc_auc_score(*_pool(by_seed_a, seeds)) - roc_auc_score(*_pool(by_seed_b, seeds))
    return {"diff": float(point), "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}
