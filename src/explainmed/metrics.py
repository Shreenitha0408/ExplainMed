"""Classification metrics with bootstrap CIs, and saliency-localisation metrics.

All localisation metrics take a saliency map `cam` (H×W, non-negative) and a
boolean region mask of the same shape.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

# --------------------------------------------------------------------------- #
# Classification
# --------------------------------------------------------------------------- #


def threshold_youden(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold maximising sensitivity + specificity − 1 (chosen on validation only)."""
    from sklearn.metrics import roc_curve

    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def point_metrics(y: np.ndarray, p: np.ndarray, thr: float) -> dict[str, float]:
    pred = p >= thr
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1); prec = tp / max(tp + fp, 1)
    return {
        "auroc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan"),
        "auprc": float(average_precision_score(y, p)) if len(np.unique(y)) > 1 else float("nan"),
        "sensitivity": sens, "specificity": spec, "precision": prec,
        "f1": 2 * prec * sens / max(prec + sens, 1e-12),
        "accuracy": (tp + tn) / len(y), "balanced_accuracy": (sens + spec) / 2,
        "brier": float(brier_score_loss(y, p)), "ece": expected_calibration_error(y, p),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn, "n": int(len(y)),
    }


def bootstrap_ci(y: np.ndarray, p: np.ndarray, thr: float, n_boot: int = 1000,
                 seed: int = 0, alpha: float = 0.05) -> dict[str, dict[str, float]]:
    """Point estimate + percentile 95% CI for every metric in `point_metrics`."""
    rng = np.random.default_rng(seed)
    est = point_metrics(y, p, thr)
    keys = [k for k in est if k not in {"tp", "tn", "fp", "fn", "n"}]
    samples = {k: [] for k in keys}
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        m = point_metrics(y[i], p[i], thr)
        for k in keys:
            samples[k].append(m[k])
    out = {}
    for k in keys:
        lo, hi = np.percentile(samples[k], [100 * alpha / 2, 100 * (1 - alpha / 2)])
        out[k] = {"value": est[k], "lo": float(lo), "hi": float(hi)}
    out["counts"] = {k: est[k] for k in ("tp", "tn", "fp", "fn", "n")}
    return out


def mean_ci(values, n_boot: int = 1000, seed: int = 0) -> dict[str, float]:
    """Mean with a percentile-bootstrap 95% CI (for per-image localisation scores)."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return {"value": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    boots = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"value": float(v.mean()), "lo": float(lo), "hi": float(hi), "n": int(len(v))}


# --------------------------------------------------------------------------- #
# Saliency localisation
# --------------------------------------------------------------------------- #


def pointing_game(cam: np.ndarray, region: np.ndarray) -> float:
    """1 if the saliency peak lies inside the region, else 0 (Zhang et al., 2018)."""
    y, x = np.unravel_index(np.argmax(cam), cam.shape)
    return float(region[y, x])


def energy_in_region(cam: np.ndarray, region: np.ndarray) -> float:
    """Fraction of total saliency mass inside the region (energy-based pointing game,
    Wang et al., Score-CAM 2020). Chance level equals the region's area fraction."""
    total = cam.sum()
    return float((cam * region).sum() / total) if total > 0 else float("nan")


def iou_at_threshold(cam: np.ndarray, region: np.ndarray, t: float = 0.5) -> float:
    pred = cam >= t * cam.max() if cam.max() > 0 else np.zeros_like(region)
    union = (pred | region).sum()
    return float((pred & region).sum() / union) if union else float("nan")


def localisation_scores(cam: np.ndarray, region: np.ndarray) -> dict[str, float]:
    return {
        "pointing_game": pointing_game(cam, region),
        "energy_in_box": energy_in_region(cam, region),
        "iou@0.5": iou_at_threshold(cam, region, 0.5),
        "box_area_frac": float(region.mean()),
    }
