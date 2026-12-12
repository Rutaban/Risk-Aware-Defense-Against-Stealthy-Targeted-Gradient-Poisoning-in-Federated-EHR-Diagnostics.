"""
defense.py

The Risk-Aware Defense (RAD) and the baseline aggregators it is compared with.

RAD scores every client update with three evidence signals.

  G_i  Geometric evidence. How far the update sits from the round's
       unweighted geometric median, measured with four statistics.
  C_i  Clinical Impact Score. The change in a clinical metric on a small
       server-held validation set (SERVER_VAL) that this update would cause.
       Two choices define a variant (see clinical_impact_scores):
         metric  "recall" (the submitted version), "two_sided" (the larger
                 of the sensitivity drop and the specificity drop),
                 "balanced_accuracy" or "auroc"
         mode    "substitute" (the update replaces the global model, the
                 submitted version) or "marginal" (leave-one-out change in the
                 provisional average of all updates)
  H_i  Historical evidence. Rolling mean of the client's own past risk.

R_i = alpha*G_i + beta*C_i + gamma*H_i, each component normalized inside the
round with the median/MAD modified z score. R_i maps to one of four tiers
(normal, down-weight, quarantine, reject), and the tier weight enters a
weighted geometric median.

Trust assumption: C_i and the FLTrust baseline both need the server to hold a
small labeled validation set. That goes beyond standard FL and is stated as a
limitation in the paper.
"""
import numpy as np
import torch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _flatten(update):
    return np.concatenate([layer.flatten() for layer in update])


def _unflatten(flat, shapes):
    out, idx = [], 0
    for shape in shapes:
        n = int(np.prod(shape))
        out.append(flat[idx:idx + n].reshape(shape))
        idx += n
    return out


# ---------------------------------------------------------------------------
# Aggregators
# ---------------------------------------------------------------------------
def geometric_median(points: np.ndarray, weights: np.ndarray = None, eps: float = 1e-6,
                      max_iter: int = 200) -> np.ndarray:
    """Weighted Weiszfeld algorithm. points: (n, d). weights: (n,) prior
    weights, all ones by default (plain geometric median)."""
    n = points.shape[0]
    if weights is None:
        weights = np.ones(n)
    active = weights > 0
    if active.sum() == 0:
        return points.mean(axis=0)
    pts, w = points[active], weights[active]
    y = np.average(pts, axis=0, weights=w)
    for _ in range(max_iter):
        dists = np.linalg.norm(pts - y, axis=1)
        dists = np.where(dists < eps, eps, dists)
        iw = w / dists
        y_new = (iw[:, None] * pts).sum(axis=0) / iw.sum()
        if np.linalg.norm(y_new - y) < eps:
            y = y_new
            break
        y = y_new
    return y


def fedavg_aggregate(client_updates, client_weights):
    total = sum(client_weights)
    n_layers = len(client_updates[0])
    return [sum(w * client_updates[i][l] for i, w in enumerate(client_weights)) / total
            for l in range(n_layers)]


def trimmed_mean_aggregate(client_updates, trim_k: int):
    """Coordinate-wise trimmed mean (Yin et al. 2018): drop the trim_k largest
    and trim_k smallest values of every coordinate, average the rest."""
    out = []
    for l in range(len(client_updates[0])):
        sorted_vals = np.sort(np.stack([u[l] for u in client_updates], axis=0), axis=0)
        n = sorted_vals.shape[0]
        k = min(trim_k, (n - 1) // 2)
        out.append((sorted_vals[k:n - k] if k > 0 else sorted_vals).mean(axis=0))
    return out


def coordinate_median_aggregate(client_updates):
    """Coordinate-wise median (Yin et al. 2018)."""
    return [np.median(np.stack([u[l] for u in client_updates], axis=0), axis=0)
            for l in range(len(client_updates[0]))]


def krum_scores(client_updates, assumed_malicious: int):
    """Krum score of each client: sum of squared distances to its n - f - 2
    nearest neighbours (Blanchard et al. 2017). Lower means more central."""
    n = len(client_updates)
    f = min(assumed_malicious, max(n - 3, 0))
    flat = np.stack([_flatten(u) for u in client_updates])
    dmat = np.linalg.norm(flat[:, None, :] - flat[None, :, :], axis=2) ** 2
    n_neighbors = max(n - f - 2, 1)
    scores = np.array([np.sort(dmat[i])[1:n_neighbors + 1].sum() for i in range(n)])  # [0] is self
    return scores, f


def multi_krum_aggregate(client_updates, assumed_malicious: int, m_select: int = None):
    """Multi-Krum: average the n - f clients with the lowest Krum scores.
    Returns (aggregate, selected indices, scores)."""
    scores, f = krum_scores(client_updates, assumed_malicious)
    n = len(client_updates)
    m_select = m_select or max(n - f, 1)
    selected = np.argsort(scores)[:m_select]
    flat = np.stack([_flatten(u) for u in client_updates])
    shapes = [p.shape for p in client_updates[0]]
    return _unflatten(flat[selected].mean(axis=0), shapes), selected.tolist(), scores


def norm_clipping_aggregate(client_updates, global_params, client_weights):
    """Norm clipping (Sun et al. 2019): every client delta is clipped to the
    median delta norm of the round, then averaged as in FedAvg.
    Returns (aggregate, delta norms)."""
    g = _flatten(global_params)
    deltas = np.stack([_flatten(u) - g for u in client_updates])
    norms = np.linalg.norm(deltas, axis=1)
    bound = np.median(norms)
    clipped = deltas * np.minimum(1.0, bound / (norms + 1e-12))[:, None]
    w = np.asarray(client_weights, dtype=float)
    agg = g + (w[:, None] * clipped).sum(axis=0) / w.sum()
    return _unflatten(agg, [p.shape for p in global_params]), norms


def fltrust_aggregate(client_updates, global_params, server_update):
    """FLTrust (Cao et al. 2021). The server trains its own reference update
    on a small trusted set. A client's trust score is the ReLU of the cosine
    similarity between its delta and the server delta. Client deltas are
    rescaled to the server delta's norm and averaged with the trust scores.
    Returns (aggregate, trust scores, cosine similarities)."""
    g = _flatten(global_params)
    g0 = _flatten(server_update) - g
    g0_norm = np.linalg.norm(g0) + 1e-12
    deltas = np.stack([_flatten(u) - g for u in client_updates])
    norms = np.linalg.norm(deltas, axis=1) + 1e-12
    cos = (deltas * g0).sum(axis=1) / (norms * g0_norm)  # row-wise products, no BLAS matmul
    trust = np.maximum(cos, 0.0)
    if trust.sum() <= 0:
        agg = g
    else:
        rescaled = deltas * (g0_norm / norms)[:, None]
        agg = g + (trust[:, None] * rescaled).sum(axis=0) / trust.sum()
    return _unflatten(agg, [p.shape for p in global_params]), trust, cos


# ---------------------------------------------------------------------------
# Evidence signals
# ---------------------------------------------------------------------------
def geometric_evidence(updates, reference_median_flat):
    """Four geometric statistics per client, relative to the round's
    unweighted geometric median, combined into one scalar G_i."""
    flat = np.stack([_flatten(u) for u in updates]).astype(np.float64)
    ref = np.asarray(reference_median_flat, dtype=np.float64)
    l2 = np.linalg.norm(flat - ref, axis=1)
    ref_norm = np.linalg.norm(ref) + 1e-9
    flat_norm = np.linalg.norm(flat, axis=1)
    # Row-wise sum instead of flat @ ref: identical values, and it avoids the
    # spurious floating-point warnings Apple's Accelerate BLAS raises in matmul.
    cos_dist = 1 - (flat * ref).sum(axis=1) / (flat_norm * ref_norm + 1e-9)
    norm_ratio = flat_norm / ref_norm
    coord_median = np.median(flat, axis=0)
    coord_mad_dev = np.median(np.abs(flat - coord_median), axis=1)
    stats = np.stack([l2, cos_dist, np.abs(norm_ratio - 1.0), coord_mad_dev], axis=1)
    z = (stats - stats.mean(axis=0)) / (stats.std(axis=0) + 1e-9)
    return z.mean(axis=1), {"l2": l2, "cosine_distance": cos_dist, "norm_ratio": norm_ratio,
                            "coord_mad_dev": coord_mad_dev}


CIS_METRICS = ("recall", "two_sided", "balanced_accuracy", "auroc")
CIS_MODES = ("substitute", "marginal")


def validation_metrics(model_ctor, n_features, params, X_val, y_val) -> dict:
    """Sensitivity (recall), specificity, balanced accuracy and AUROC of the
    model `params` on the server validation set."""
    from model import set_parameters
    from sklearn.metrics import roc_auc_score
    m = model_ctor(n_features)
    set_parameters(m, params)
    m.eval()
    with torch.no_grad():
        probs = torch.sigmoid(m(X_val)).numpy()
    y = y_val.numpy() if hasattr(y_val, "numpy") else np.asarray(y_val)
    pos, neg = y == 1, y == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return {"recall": 0.0, "specificity": 0.0, "balanced_accuracy": 0.0, "auroc": 0.5}
    pred = probs > 0.5
    sens = float((pred & pos).sum() / pos.sum())
    spec = float((~pred & neg).sum() / neg.sum())
    return {"recall": sens, "specificity": spec, "balanced_accuracy": (sens + spec) / 2.0,
            "auroc": float(roc_auc_score(y, probs))}


def _harm(before: dict, after: dict, metric: str) -> float:
    """Harm of moving from `before` to `after`. Positive means worse.
    "two_sided" is the larger of the sensitivity drop and the specificity
    drop, so damage to either class counts and a gain in one class cannot
    hide a loss in the other."""
    if metric == "two_sided":
        return max(before["recall"] - after["recall"], before["specificity"] - after["specificity"])
    return before[metric] - after[metric]


def clinical_impact_scores(model_ctor, n_features, client_updates, current_global_params,
                            X_val, y_val, metric: str = "recall", mode: str = "substitute"):
    """C_i for every client. Positive C_i means the update is harmful.

    mode="substitute": compare the current global model with u_i adopted AS
        the global model (the submitted definition).
    mode="marginal":   compare the mean of all updates except i with the mean
        of all updates (leave-one-out effect on the provisional aggregate).
    metric: "recall" (submitted), "two_sided", "balanced_accuracy", "auroc"."""
    if metric not in CIS_METRICS:
        raise ValueError(f"metric must be one of {CIS_METRICS}, got {metric!r}")
    if mode not in CIS_MODES:
        raise ValueError(f"mode must be one of {CIS_MODES}, got {mode!r}")

    def V(params):
        return validation_metrics(model_ctor, n_features, params, X_val, y_val)

    n = len(client_updates)
    if mode == "substitute":
        before = V(current_global_params)
        return np.array([_harm(before, V(u), metric) for u in client_updates])

    n_layers = len(client_updates[0])
    total = [sum(u[l] for u in client_updates) for l in range(n_layers)]
    with_all = V([t / n for t in total])
    return np.array([_harm(V([(total[l] - client_updates[i][l]) / (n - 1) for l in range(n_layers)]), with_all, metric)
                     for i in range(n)])


# ---------------------------------------------------------------------------
# Historical evidence
# ---------------------------------------------------------------------------
class HistoricalEvidenceStore:
    def __init__(self, window: int = 5):
        self.window = window
        self.history = {}  # client_id -> list of past R_i

    def update(self, client_id, risk: float):
        self.history.setdefault(client_id, []).append(risk)

    def score(self, client_id) -> float:
        """H_i: mean of the client's own risk scores over the trailing window
        (0 before any history exists)."""
        hist = self.history.get(client_id, [])
        return float(np.mean(hist[-self.window:])) if hist else 0.0


# ---------------------------------------------------------------------------
# Risk score and graded mitigation
# ---------------------------------------------------------------------------
# Fixed before any attack evaluation as a balanced design choice. The grid
# search in experiments/tune_risk_weights.py cannot separate the candidates on
# the synthetic cohort (most of them tie), so it is not used as a selection.
DEFAULT_WEIGHTS = {"alpha": 0.4, "beta": 0.4, "gamma": 0.2}
GH_WEIGHTS = {"alpha": 0.4, "beta": 0.0, "gamma": 0.2}

MITIGATION_TIER_FRACTIONS = [
    ("normal", 0.0, 0.50, 1.0),
    ("down_weight", 0.50, 0.75, 0.3),
    ("quarantine", 0.75, 0.90, 0.0),
    ("reject", 0.90, np.inf, 0.0),
]


def robust_znorm(x):
    """Median/MAD modified z score (Iglewicz and Hoaglin 1993), clipped to
    +-8. Mean/std normalization lets an outlier inflate the very standard
    deviation it is scored against (masking); the median and MAD do not move
    with the outlier. The clip bounds the blow-up when more than half of the
    values in a round are identical and the MAD is close to zero."""
    x = np.asarray(x, dtype=float)
    med = np.median(x)
    mad = np.median(np.abs(x - med)) + 1e-9
    return np.clip(0.6745 * (x - med) / mad, -8.0, 8.0)


def compute_risk_scores(g_raw, c_raw, h_raw, weights=DEFAULT_WEIGHTS):
    G, C, H = robust_znorm(g_raw), robust_znorm(c_raw), robust_znorm(h_raw)
    R = weights["alpha"] * G + weights["beta"] * C + weights["gamma"] * H
    return R, G, C, H


def mitigation_decision(risk_score: float, n_clients: int, calibrated_thresholds=None):
    """Map a risk score to (tier, aggregation weight).

    calibrated_thresholds=(t_dw, t_q, t_rej): cutoffs in raw R units fitted on
        attack-free calibration runs (calibrate_thresholds). Used for every
        reported RAD result.
    calibrated_thresholds=None: fallback used only inside the calibration
        runs themselves, where no cutoffs exist yet. Tier bounds are fractions
        of sqrt(n_clients - 1), the largest |z| one point can reach."""
    if calibrated_thresholds is not None:
        t_dw, t_q, t_rej = calibrated_thresholds
        if risk_score < t_dw:
            return "normal", 1.0
        elif risk_score < t_q:
            return "down_weight", 0.3
        elif risk_score < t_rej:
            return "quarantine", 0.0
        return "reject", 0.0

    max_z = np.sqrt(max(n_clients - 1, 1))
    # A negative risk score means "safer than the median client". Clamp it to
    # 0 so it lands in the normal tier; every bracket starts at 0, and without
    # the clamp a negative value matched none of them and was rejected.
    frac = max(risk_score, 0.0) / max_z
    for tier_name, lo, hi, w in MITIGATION_TIER_FRACTIONS:
        if lo <= frac < hi:
            return tier_name, w
    return "reject", 0.0


def calibrate_thresholds(r_scores_honest_reference, percentiles=(70, 90, 97)):
    """Tier cutoffs = the 70th, 90th and 97th percentiles of the pooled risk
    scores of attack-free calibration runs under the deployment's own
    partitioning regime."""
    r = np.asarray(r_scores_honest_reference)
    return tuple(float(np.percentile(r, p)) for p in percentiles)
