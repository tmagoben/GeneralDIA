"""Block Nyström transport on a rectangular set of physical H3+ overlaps."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .frame_transport import RANK_RTOL as RANK_RTOL
from .frame_transport import _indices, _real, fit_frame_transport
from .h3plus_manifold import _design
from .h3plus_transport import TransportFit

MIN_AXIS_RATIO = 0.15


def _modes(positions: ArrayLike) -> NDArray[np.float64]:
    # Linear columns in dev11's ordered polynomial basis: t, x, y.
    return _design(positions)[:, [10, 4, 1]]


def distortion_ratio(positions: ArrayLike, landmarks: Sequence[int]) -> float:
    """Ratio of the two E-mode singular values for selected (N,3,3) triangles in Å.

    Distortions are relative to equilateral, not the sample centroid. Invalid
    real coordinates, duplicate indices and out-of-range indices raise ValueError.
    """
    modes = _modes(positions)
    xy = modes[_indices(landmarks, len(modes)), 1:]
    s = np.linalg.svd(xy, compute_uv=False)
    return float(s[-1] / s[0]) if len(s) == 2 and s[0] > 1e-12 else 0.0


def select_landmarks(positions: ArrayLike, anchors: Sequence[int], count: int = 11) -> list[int]:
    """Greedy regularized log-volume design using training geometry alone.

    Use aligned (N,3,3) triangles in Å. Keep the supplied anchors.
    Resolve roundoff ties by input order, without
    using energies, overlaps or any validation labels. Invalid budgets, bad
    indices or inadequate distortion coverage raise ValueError.
    """
    t, x, y = _modes(positions).T
    ids = _indices(anchors, len(t))
    if type(count) is not int or not len(ids) <= count <= len(t):
        raise ValueError("invalid landmark budget")
    design = np.column_stack((np.ones_like(t), t, x, y, t * t, t * x, t * y, x * x, x * y, y * y))
    while len(ids) < count:
        rows = design[ids]
        info = rows.T @ rows + 1e-6 * np.eye(design.shape[1])
        gain = np.log1p((design * np.linalg.solve(info, design.T).T).sum(axis=1))
        gain[ids] = -np.inf
        ids.append(int(np.flatnonzero(gain >= gain.max() - 1e-8)[0]))
    if distortion_ratio(positions, ids) < MIN_AXIS_RATIO:
        raise ValueError("landmarks must cover both distortion axes")
    return ids


@dataclass(frozen=True)
class SparseFit:
    """A dev12-compatible predictor plus the training diagnostics."""

    transport: TransportFit
    landmark_indices: tuple[int, ...]
    distinct_pairs: int
    axis_ratio: float
    rank: int
    retained_condition: float
    minimum_anchor_singular: float


def fit_sparse_transport(
    positions: ArrayLike, columns: ArrayLike, landmarks: Sequence[int], anchor_index: int
) -> SparseFit:
    """Fit from S[i,l] = Phi_i.T @ Phi_landmarks[l] of shape (N,M,K,K).

    Positions are (N,3,3) aligned triangles in Å. Overlaps are dimensionless.
    Preserve both signs of the real orthogonal frame. Duplicate indices, an
    absent reference, weak coverage or inconsistent data raise ValueError.
    No unobserved pair is required or filled with zero. The landmark block
    must be PSD and observations must admit compatible unit frame norms.
    """
    design = _design(positions)
    n = len(design)
    ids = _indices(landmarks, n)
    m = len(ids)
    if type(anchor_index) is not int or anchor_index not in ids:
        raise ValueError("the anchor must be a landmark")
    c = _real(columns)
    if c.shape not in ((n, m, 3, 3), (n, m, 6, 6)):
        raise ValueError("expected N x M overlap blocks for three or six states")
    ratio = distortion_ratio(positions, ids)
    if ratio < MIN_AXIS_RATIO:
        raise ValueError("landmarks must cover both distortion axes")
    fit = fit_frame_transport(design, c, ids, anchor_index)
    return SparseFit(
        TransportFit(fit.coefficients),
        tuple(ids),
        m * (2 * n - m - 1) // 2,
        ratio,
        fit.coefficients.shape[1],
        fit.retained_condition,
        fit.minimum_anchor_singular,
    )
