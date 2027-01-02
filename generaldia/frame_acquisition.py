"""Sequential training overlap acquisition in an arbitrary molecular chart."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .frame_transport import _features, _indices, _nystrom, _real

DEFAULT_TOLERANCE = 2.5e-5
TIE_ATOL = 1e-9


@dataclass(frozen=True)
class FrameStep:
    """One measured prefix. Residual maxima follow the supplied cutoff order."""

    count: int
    pairs: int
    coverage: float
    maxima: tuple[float, ...]
    next_index: int | None


@dataclass(frozen=True)
class FrameDesign:
    """Training-only selection, (N,M,K,K) overlaps, prefix history and cap status."""

    indices: tuple[int, ...]
    columns: NDArray[np.float64]
    trace: tuple[FrameStep, ...]
    satisfied: bool


def _projection(
    columns: NDArray[np.float64], ids: list[int]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Raw unaligned coordinates and maximum missing squared norm at every row."""
    n, _, k, _ = columns.shape
    b, _, _ = _nystrom(columns, ids)
    b = b.reshape(n, k, -1)
    eigenvalues = np.linalg.eigvalsh(np.eye(k) - b @ b.swapaxes(1, 2))
    return b, np.maximum(eigenvalues[:, -1], 0.0)


def _coverage(value: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.floating, np.integer))
        or not 0 <= value <= 1 + 1e-12
    ):
        raise ValueError("invalid coverage score or threshold")
    return float(value)


def acquire_frame_landmarks(
    features: ArrayLike,
    read_column: Callable[[int], ArrayLike],
    *,
    anchors: Sequence[int],
    cutoffs: Sequence[int],
    tolerance: float = DEFAULT_TOLERANCE,
    min_landmarks: int | None = None,
    max_landmarks: int = 16,
    coverage: Callable[[tuple[int, ...]], float] | None = None,
    minimum_coverage: float = 0.0,
) -> FrameDesign:
    """Acquire shared overlap columns for nested state counts in increasing order.

    features is a full-rank real (N,P) design for one molecule and basis.
    read_column(j) returns real dimensionless (N,K,K) physical overlaps,
    with K the largest cutoff. coverage optionally scores each prefix
    of indices in [0,1]. Once min_landmarks columns are acquired, stop
    when the residual and optional coverage criteria are met. The minimum
    defaults to the number of anchors. To request a fixed prefix, set
    min_landmarks and max_landmarks to the same count. The default tolerance was
    chosen on H3+ and needs validation for each new application.

    Raise ValueError for malformed arrays, indices, coverage or controls.
    A cap hit with unmet criteria returns satisfied=False.
    """
    n = len(_features(features))
    if not callable(read_column) or (coverage is not None and not callable(coverage)):
        raise ValueError("expected callable column reader and optional coverage callback")
    try:
        sizes = tuple(cutoffs)
    except TypeError as exc:
        raise ValueError("expected a sequence of cutoffs") from exc
    if (
        not sizes
        or any(type(v) is not int or v < 1 for v in sizes)
        or sorted(set(sizes)) != list(sizes)
    ):
        raise ValueError("expected strictly increasing positive integer cutoffs")
    k = sizes[-1]
    if _coverage(minimum_coverage) > 1 or (coverage is None and minimum_coverage):
        raise ValueError("invalid minimum coverage or missing callback")
    ids = _indices(anchors, n)
    if type(max_landmarks) is not int or not len(ids) <= max_landmarks <= n:
        raise ValueError("invalid landmark cap")
    if min_landmarks is None:
        min_landmarks = len(ids)
    if type(min_landmarks) is not int or not len(ids) <= min_landmarks <= max_landmarks:
        raise ValueError("invalid minimum landmark count")
    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, (int, float, np.floating))
        or not 0 < tolerance < 1
    ):
        raise ValueError("expected a residual tolerance between zero and one")
    trace = []
    acquired = []
    while True:
        for index in ids[len(acquired) :]:
            column = _real(read_column(index)).copy()
            if column.shape != (n, k, k):
                raise ValueError("expected a real (N,K,K) overlap column")
            if not np.allclose(column[index], np.eye(k), rtol=0, atol=1e-9):
                raise ValueError("invalid self-overlap")
            if np.linalg.svd(column, compute_uv=False).max() > 1 + 1e-9:
                raise ValueError("training overlap is not a contraction")
            acquired.append(column)
        columns = np.stack(acquired, axis=1)
        # Score every row. Rank truncation can leave a residual at a landmark.
        residuals = [_projection(columns[:, :, :size, :size], ids)[1] for size in sizes]
        scores = np.maximum.reduce(residuals)
        ratio = 1.0 if coverage is None else _coverage(coverage(tuple(ids)))
        m = len(ids)
        satisfied = bool(
            m >= min_landmarks and scores.max() <= tolerance and ratio >= minimum_coverage
        )
        pivot = None
        if not satisfied and m < max_landmarks:
            scores[ids] = -np.inf
            pivot = int(np.flatnonzero(scores >= scores.max() - TIE_ATOL)[0])
        trace.append(
            FrameStep(
                m,
                m * (2 * n - m - 1) // 2,
                ratio,
                tuple(float(r.max()) for r in residuals),
                pivot,
            )
        )
        if pivot is None:
            columns.setflags(write=False)
            return FrameDesign(tuple(ids), columns, tuple(trace), satisfied)
        ids.append(pivot)
