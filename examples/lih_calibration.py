"""Separate magnitude calibration from held-out evaluation of the dev16 warning."""

from __future__ import annotations

import numpy as np


def _nonnegative(values, ndim):
    x = np.asarray(values)
    if x.ndim != ndim or not x.size or x.dtype.kind not in "iuf":
        raise ValueError("expected nonempty real data of the specified dimension")
    x = x.astype(float, copy=False)
    if not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError("expected finite nonnegative data")
    return x


def _paired(disagreement, error):
    d, e = _nonnegative(disagreement, 1), _nonnegative(error, 1)
    if d.shape != e.shape:
        raise ValueError("expected paired per-source vectors")
    return d, e


def calibrate(disagreement, error):
    """Fit one scale and the constant median benchmark on calibration sources only."""
    d, e = _paired(disagreement, error)
    if not d.any():
        raise ValueError("zero total calibration disagreement")
    return {"scale": float(e.sum() / d.sum()), "median": float(np.median(e))}


def score(calibration, disagreement, error):
    """Compare fixed forecasts on final sources, normalized by the zero forecast's L1 error."""
    from scipy.stats import spearmanr

    d, e = _paired(disagreement, error)
    if not e.any():
        raise ValueError("zero total test error")
    scaled = d * _nonnegative(calibration["scale"], 0)
    median = _nonnegative(calibration["median"], 0)

    def ratio(forecast):
        return float(np.abs(forecast - e).sum() / e.sum())

    rho = None
    if np.ptp(scaled) and np.ptp(e):
        rho = float(spearmanr(scaled, e).statistic)
    q, baseline = ratio(scaled), ratio(median)
    return {
        "raw": ratio(d),
        "scaled": q,
        "median": baseline,
        "spearman": rho,
        "passes": rho is not None and rho > 0 and q < min(1.0, baseline),
    }
