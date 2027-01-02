"""Polynomial features and bond-length derivatives for transport fitting."""

from __future__ import annotations

from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .frame_transport import _real


def chebyshev_features(
    lengths: ArrayLike, *, center: float, scale: float, degree: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return first-kind polynomials and their derivatives with respect to length.

    For N lengths in Å use z = (length - center) / scale, with center and
    scale in Å. Both (N, degree+1) arrays start at degree zero. Features
    are dimensionless and derivatives in Å⁻¹. Raise ValueError for invalid
    vectors, scalars, degrees or nonfinite results.
    """
    if isinstance(degree, bool) or not isinstance(degree, Integral) or degree < 0:
        raise ValueError("expected a nonnegative integer degree")
    degree = int(degree)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            r, offset, width = map(_real, (lengths, center, scale))
            if r.ndim != 1 or not len(r):
                raise ValueError("expected a nonempty vector of lengths")
            if offset.ndim or width.ndim or width <= 0:
                raise ValueError("expected scalar center and positive scalar scale")
            x = np.ones((len(r), degree + 1))
            dx = np.zeros_like(x)
            if degree:
                z = (r - offset) / width
                x[:, 1], dx[:, 1] = z, 1 / width
                # Differentiate the recurrence directly, including at z = ±1.
                for j in range(2, degree + 1):
                    x[:, j] = 2 * z * x[:, j - 1] - x[:, j - 2]
                    dx[:, j] = 2 * (x[:, j - 1] / width + z * dx[:, j - 1]) - dx[:, j - 2]
            return x, dx
    except FloatingPointError as exc:
        raise ValueError("nonfinite Chebyshev features or derivatives") from exc
