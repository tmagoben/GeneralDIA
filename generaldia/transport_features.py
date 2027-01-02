"""Molecular transport features and their Cartesian directional derivatives."""

from __future__ import annotations

from math import sqrt
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .frame_transport import _real
from .h3plus_manifold import _design


def _bonds(
    positions: ArrayLike, velocities: ArrayLike, atoms: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute bond lengths and rates for ordered pairs 01, 02, 12 as applicable."""
    xyz, v = _real(positions), _real(velocities)
    if xyz.ndim != 3 or not len(xyz) or xyz.shape[1:] != (atoms, 3) or v.shape != xyz.shape:
        raise ValueError(f"expected matching nonempty (N,{atoms},3) positions and velocities")
    i, j = np.triu_indices(atoms, 1)
    edges = xyz[:, i] - xyz[:, j]
    lengths = np.linalg.norm(edges, axis=-1)
    if np.any(lengths == 0):
        raise ValueError("bond derivatives require distinct positions")
    rates = np.sum((edges / lengths[..., None]) * (v[:, i] - v[:, j]), axis=-1)
    return xyz, lengths, rates


def triangle_features(
    positions: ArrayLike, velocities: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the H3+ polynomial design and its analytic directional derivative.

    Supply real (N,3,3) labeled proton positions in Å and matching velocities
    in Å per path parameter. The returned (N,30) arrays have the dev11
    feature order and units of one and inverse path parameter respectively.
    Raise ValueError for incompatible batches, degenerate triangles or
    nonfinite inputs or results.
    """
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            xyz, _, rates = _bonds(positions, velocities, 3)
            features = _design(xyz)
            a, b, c = rates.T
            dt = (a + b + c) / 3 / 0.025
            dx = (2 * a - b - c) / sqrt(6) / 0.09
            dy = (b - c) / sqrt(2) / 0.09

            # Differentiate by lowering powers. Dividing by t, x or y would
            # be singular on the reference geometry and on symmetry axes.
            powers = [(i, j, k) for i in range(3) for j in range(4) for k in range(4 - j)]
            terms = dict(zip(powers, features.T, strict=True))
            derivative = np.zeros_like(features)
            for col, (i, j, k) in enumerate(powers):
                if i:
                    derivative[:, col] += i * dt * terms[i - 1, j, k]
                if j:
                    derivative[:, col] += j * dx * terms[i, j - 1, k]
                if k:
                    derivative[:, col] += k * dy * terms[i, j, k - 1]
            return features, derivative
    except FloatingPointError as exc:
        raise ValueError("nonfinite triangle features or derivatives") from exc


def diatomic_features(
    positions: ArrayLike,
    velocities: ArrayLike,
    *,
    center: float,
    scale: float,
    degree: int = 5,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return powers of (bond - center) / scale and their analytic derivatives.

    positions and velocities have shape (N,2,3) in Å and Å per path parameter.
    center and scale are real scalars in Å. Both output arrays have shape
    (N,degree+1), with powers from zero through degree. Features are
    dimensionless and derivatives are per path parameter. Raise ValueError
    for incompatible batches, coincident atoms, a nonpositive scale, a
    non-integer or negative degree, or nonfinite inputs or results.
    """
    if isinstance(degree, bool) or not isinstance(degree, Integral) or degree < 0:
        raise ValueError("expected a nonnegative integer degree")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            offset, width = _real(center), _real(scale)
            if offset.ndim or width.ndim or width <= 0:
                raise ValueError("expected scalar center and positive scalar scale")
            _, lengths, rates = _bonds(positions, velocities, 2)
            powers = np.arange(int(degree) + 1)
            features = ((lengths - offset) / width) ** powers
            derivative = np.zeros_like(features)
            derivative[:, 1:] = (rates / width) * powers[1:] * features[:, :-1]
            return features, derivative
    except FloatingPointError as exc:
        raise ValueError("nonfinite diatomic features or derivatives") from exc
