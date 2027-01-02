"""Estimate short-step projection losses from two bands of a uniform training grid."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .frame_transport import _real


@dataclass(frozen=True)
class LossStencil:
    """Dimensionless symmetric losses at spacing, twice spacing and the requested step.

    Each (number of blocks, number of centers) array follows the supplied
    block order. The center grid is defined by the calling stencil.
    """

    near: NDArray[np.float64]
    far: NDArray[np.float64]
    estimate: NDArray[np.float64]


def _blocks(blocks: Sequence[Sequence[int]]) -> list[list[int]]:
    try:
        groups = [list(group) for group in blocks]
    except TypeError as exc:
        raise ValueError("expected a sequence of source blocks") from exc
    if not groups or any(not group for group in groups):
        raise ValueError("expected nonempty source blocks")
    if any(
        isinstance(i, bool) or not isinstance(i, Integral) or i < 0
        for group in groups
        for i in group
    ):
        raise ValueError("expected nonnegative integer source indices")
    if any(len(set(g)) != len(g) for g in groups) or len(set(map(frozenset, groups))) != len(
        groups
    ):
        raise ValueError("duplicate source index or block")
    return groups


def training_loss_stencil(
    read_pair: Callable[[int, int], ArrayLike],
    n: int,
    *,
    spacing: float,
    step: float,
    blocks: Sequence[Sequence[int]],
) -> LossStencil:
    """Estimate local symmetric loss from unordered training links only.

    Supply n >= 5 aligned, uniformly spaced frames through read_pair(i,j).
    This must return real (K,K) overlaps with bra at i and ket at j. For
    each zero-based source block B, the directed loss is one minus the
    squared Frobenius norm of overlap rows B divided by len(B). The full
    K-state target and the average over B remove sensitivity to rotations
    within B. Average both directions out of each center at each distance.
    For n >= 6 the two bands cost n-3 and n-2 distinct pairs (four total
    for n = 5). No overlap is requested in both orientations.

    For a smooth path the symmetric loss L(h) = a h² + b h⁴ + O(h⁶).
    With d = spacing, extrapolate L(h)/h² linearly in h² from d and 2d
    to 0 < step <= d in the same units. This is a training proxy, with
    no error guarantee outside the smooth regime. Raise ValueError for
    malformed inputs, noncontractive overlaps or negative extrapolation
    beyond roundoff.
    """
    if not callable(read_pair) or not isinstance(n, Integral) or n < 5:
        raise ValueError("expected a pair reader and at least five training frames")
    if any(isinstance(v, bool) or not isinstance(v, Real) for v in (spacing, step)):
        raise ValueError("expected real scalar spacing and step")
    if not 0 < step <= spacing < np.inf:
        raise ValueError("expected 0 < step <= spacing with finite spacing")
    u = (float(step) / float(spacing)) ** 2
    if u == 0:
        raise ValueError("squared step ratio underflow")
    n = int(n)
    groups = _blocks(blocks)
    largest = max(map(max, groups))
    k = None
    near = np.zeros((len(groups), n - 4))
    far = np.zeros_like(near)
    for distance, band in ((1, near), (2, far)):
        for i in range(n - distance):
            j = i + distance
            if not (2 <= i < n - 2 or 2 <= j < n - 2):
                continue
            s = _real(read_pair(i, j))
            if k is None:
                k = len(s) if s.ndim == 2 else 0
                if k <= largest:
                    raise ValueError("source index out of range for overlap")
            if s.shape != (k, k) or not np.isfinite(s).all():
                raise ValueError("expected consistent square overlaps")
            if np.linalg.svd(s, compute_uv=False)[0] > 1 + 1e-12:
                raise ValueError("training overlap is not a contraction")
            for center, block in ((i, s), (j, s.T)):
                if 2 <= center < n - 2:
                    loss = np.maximum(1 - np.sum(block**2, axis=1), 0)
                    for row, group in enumerate(groups):
                        band[row, center - 2] += 0.5 * loss[group].mean()

    normalized = near + (1 - u) * (near - 0.25 * far) / 3
    if normalized.min() < -1e-12:
        raise ValueError("negative extrapolated training loss")
    estimate = u * np.maximum(normalized, 0)
    for array in (near, far, estimate):
        array.setflags(write=False)
    return LossStencil(near, far, estimate)
