"""Local polynomial features for transport on a bounded one-dimensional path."""

from __future__ import annotations

from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .frame_transport import _real


def spline_features(
    lengths: ArrayLike, *, lower: float, upper: float, degree: int, intervals: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return uniform clamped B-splines and first derivatives with respect to length.

    For N lengths, each matrix has shape (N, intervals + degree). The first
    contains dimensionless features and the second has inverse length units.
    Simple internal knots ensure continuous first derivatives for degree >= 2.
    The two endpoints have multiplicity degree + 1 and use inward limits.
    At most degree + 1 features are nonzero at a given length. Use the same
    bounds, degree and interval count for training and prediction.

    Raise ValueError for malformed inputs, nonfinite derivatives or lengths
    outside the closed interval beyond floating-point roundoff.
    """
    if isinstance(degree, bool) or not isinstance(degree, Integral) or degree < 2:
        raise ValueError("expected an integer degree of at least two")
    if isinstance(intervals, bool) or not isinstance(intervals, Integral) or intervals < 1:
        raise ValueError("expected a positive integer interval count")
    degree, intervals = int(degree), int(intervals)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            r, lo, hi = map(_real, (lengths, lower, upper))
            if r.ndim != 1 or not len(r):
                raise ValueError("expected a nonempty vector of lengths")
            if lo.ndim or hi.ndim or hi <= lo:
                raise ValueError("expected strictly increasing scalar bounds")
            width = hi - lo
            tol = 4 * np.finfo(float).eps * max(abs(lo), abs(hi))
            if lo - r.min() > tol or r.max() - hi > tol:
                raise ValueError("length outside spline domain")
            z = ((np.clip(r, lo, hi) - lo) / width)[:, None]
            knots = np.r_[np.zeros(degree), np.linspace(0, 1, intervals + 1), np.ones(degree)]
            # Start at degree zero. The last span includes its right endpoint.
            span = np.searchsorted(knots, z[:, 0], side="right") - 1
            values = np.zeros((len(r), len(knots) - 1))
            values[np.arange(len(r)), np.minimum(span, degree + intervals - 1)] = 1
            for p in range(1, degree + 1):
                # Cox-de Boor recurrence. Zero spans contribute zero at repeated knots.
                widths = knots[p:] - knots[:-p]
                ratios = np.divide(values, widths, out=np.zeros_like(values), where=widths > 0)
                left, right = ratios[:, :-1], ratios[:, 1:]
                values = (z - knots[: -p - 1]) * left + (knots[p + 1 :] - z) * right
            derivatives = degree * (left - right) / width
            return values, derivatives
    except FloatingPointError as exc:
        raise ValueError("nonfinite spline features or derivatives") from exc
