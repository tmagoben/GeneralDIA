"""Sequential acquisition of shared three- and six-singlet landmark columns."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .frame_acquisition import DEFAULT_TOLERANCE as DEFAULT_TOLERANCE
from .frame_acquisition import TIE_ATOL as TIE_ATOL
from .frame_acquisition import _projection as _projection
from .frame_acquisition import acquire_frame_landmarks
from .h3plus_manifold import _design
from .h3plus_sparse import MIN_AXIS_RATIO, distortion_ratio


@dataclass(frozen=True)
class AcquisitionStep:
    """One prefix of the landmark sequence, with dimensionless residual maxima."""

    count: int
    pairs: int
    axis_ratio: float
    worst_three: float
    worst_six: float
    next_index: int | None


@dataclass(frozen=True)
class AdaptiveDesign:
    """Selected indices, measured (N,M,6,6) overlaps and the complete decision trace.

    A capped design may be unsatisfactory. Check satisfied before passing the
    first K states of the measured columns to fit_sparse_transport.
    """

    indices: tuple[int, ...]
    columns: NDArray[np.float64]
    trace: tuple[AcquisitionStep, ...]
    satisfied: bool


def acquire_landmarks(
    positions: ArrayLike,
    read_column: Callable[[int], ArrayLike],
    *,
    anchors: Sequence[int] = (0, 1, 2),
    tolerance: float = DEFAULT_TOLERANCE,
    max_landmarks: int = 16,
) -> AdaptiveDesign:
    """Choose landmarks from measured training columns alone.

    positions are N labeled (3,3) triangles in Å. read_column(j) supplies real
    dimensionless (N,6,6) overlaps with states at i in rows and states at j
    in columns. Calls occur once per selected index, starting with anchors.
    Both cutoffs use the same ordered singlet frames. tolerance is an absolute
    squared-norm residual for raw training projections, not an accuracy
    guarantee on the regressed transport or on unseen geometries.

    Raise ValueError for inconsistent data, invalid controls or rank-deficient
    geometry. Reaching the cap without meeting both coverage and residual
    requirements returns satisfied=False, with no unrequested acquisitions.
    """
    result = acquire_frame_landmarks(
        _design(positions),
        read_column,
        anchors=anchors,
        cutoffs=(3, 6),
        tolerance=tolerance,
        max_landmarks=max_landmarks,
        coverage=lambda ids: distortion_ratio(positions, ids),
        minimum_coverage=MIN_AXIS_RATIO,
    )
    trace = tuple(
        AcquisitionStep(step.count, step.pairs, step.coverage, *step.maxima, step.next_index)
        for step in result.trace
    )
    return AdaptiveDesign(result.indices, result.columns, trace, result.satisfied)
