"""Local real H3+ Hamiltonians and electronic dipoles in a common anchor frame."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import numpy as np
from numpy.typing import ArrayLike, NDArray

MIN_SINGULAR = 0.85
MIN_ISOLATION = 1e-3


def _real(data: ArrayLike) -> NDArray[np.float64]:
    array = np.asarray(data)
    if array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise ValueError("expected finite real data")
    return array.astype(np.float64, copy=False)


def _symmetric(data: NDArray[np.float64]) -> None:
    if not np.allclose(data, data.swapaxes(-1, -2), rtol=0, atol=1e-10):
        raise ValueError("operators must be symmetric")


def anchor_operators(
    overlaps: ArrayLike, energies: ArrayLike, dipoles: ArrayLike, n_states: int
) -> tuple[NDArray[np.float64], float]:
    """Transport the lowest three or six states into a fixed equilateral basis.

    Supply full (N,M,M) physical overlaps with anchor states in rows, sorted
    energies (N,M) in hartree and electronic dipoles (N,3,M,M) in e*bohr.
    Returns (N,4,K,K) operators ordered H, mu_x, mu_y, mu_z and the smallest
    retained singular value over the batch. The anchor must use the same cutoff.
    """
    s, e, d = map(_real, (overlaps, energies, dipoles))
    k = n_states
    if type(k) is not int or k not in (3, 6):
        raise ValueError("expected a three- or six-singlet cutoff")
    if e.ndim != 2 or not len(e) or e.shape[1] < k:
        raise ValueError("expected a nonempty batch of spectra covering the cutoff")
    n, m = e.shape
    if s.shape != (n, m, m) or d.shape != (n, 3, m, m):
        raise ValueError("inconsistent singlet frame dimensions")
    _symmetric(d)
    gaps = np.diff(e, axis=1)
    if gaps.min() < -1e-12:
        raise ValueError("expected energies in increasing order")
    for boundary in {1, 3, k}:
        if boundary < m and gaps[:, boundary - 1].min() < MIN_ISOLATION:
            raise ValueError(f"singlet manifold is unresolved at boundary {boundary}")
    if np.linalg.svd(s, compute_uv=False).max() > 1 + 1e-9:
        raise ValueError("physical overlaps must be contractions")
    # Truncate first. Reflections are essential for arbitrary electronic signs.
    left, sigma, right_t = np.linalg.svd(s[:, :k, :k])
    floor = float(sigma.min())
    if floor < MIN_SINGULAR:
        raise ValueError("poorly conditioned projection onto the anchor")
    q = left @ right_t
    h = (q * e[:, None, :k]) @ q.transpose(0, 2, 1)
    mu = q[:, None] @ d[:, :, :k, :k] @ q[:, None].swapaxes(-2, -1)
    return np.concatenate((h[:, None], mu), axis=1), floor


def _design(positions: ArrayLike) -> NDArray[np.float64]:
    xyz = _real(positions)
    if xyz.ndim != 3 or xyz.shape[1:] != (3, 3) or not len(xyz):
        raise ValueError("expected a nonempty (N,3,3) batch of proton positions")
    edges = xyz[:, [0, 0, 1]] - xyz[:, [1, 2, 2]]
    if np.any(np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1) < 1e-10):
        raise ValueError("expected nondegenerate triangles")
    a, b, c = np.linalg.norm(edges, axis=-1).T
    t = ((a + b + c) / 3 - 0.875) / 0.025
    x = (2 * a - b - c) / sqrt(6) / 0.09
    y = (b - c) / sqrt(2) / 0.09
    return np.stack(
        [t**i * x**j * y**k for i in range(3) for j in range(4) for k in range(4 - j)],
        axis=1,
    )


@dataclass(frozen=True)
class ManifoldFit:
    """Least-squares operators expressed in the training anchor and Cartesian axes."""

    coefficients: NDArray[np.float64]
    condition_number: float

    def predict(self, positions: ArrayLike) -> NDArray[np.float64]:
        """Evaluate (N,4,K,K) operators in the aligned frame from bond lengths in Å."""
        return np.tensordot(_design(positions), self.coefficients, axes=1)


def fit_manifold(positions: ArrayLike, operators: ArrayLike) -> ManifoldFit:
    """Fit all four operators on one full-rank 30-column polynomial design.

    Positions are labeled, equilateral-aligned (N,3,3) triangles in angstrom.
    Dipoles use those fixed axes. No laboratory-frame rotation is inferred.
    """
    design = _design(positions)
    ops = _real(operators)
    if ops.shape not in ((len(design), 4, 3, 3), (len(design), 4, 6, 6)):
        raise ValueError("expected one set of four 3x3 or 6x6 operators per geometry")
    _symmetric(ops)
    coeff, _, rank, sigma = np.linalg.lstsq(design, ops.reshape(len(ops), -1), rcond=None)
    if rank != design.shape[1]:
        raise ValueError("training geometries do not span the polynomial basis")
    coeff = coeff.reshape(-1, *ops.shape[1:])
    return ManifoldFit((coeff + coeff.swapaxes(-2, -1)) / 2, float(sigma[0] / sigma[-1]))
