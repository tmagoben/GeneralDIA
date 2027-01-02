"""Choose a polynomial degree and a nested training overlap budget."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike

from .frame_acquisition import DEFAULT_TOLERANCE, acquire_frame_landmarks
from .frame_transport import FrameTransport, _features, _real, fit_frame_transport


@dataclass(frozen=True)
class DegreeTrial:
    """One candidate tested on the currently available landmark columns."""

    count: int
    degree: int
    residual: float
    score: float
    eligible: bool


@dataclass(frozen=True)
class TransportSelection:
    """Selected fit and all budget decisions, including unsuccessful attempts.

    indices identifies columns used for the returned fit. acquired includes
    every column read, even if the best fallback used fewer. Check satisfied
    before adopting a model. Count any auxiliary scoring links separately.
    """

    model: FrameTransport
    degree: int
    indices: tuple[int, ...]
    acquired: tuple[int, ...]
    satisfied: bool
    trials: tuple[DegreeTrial, ...]


def select_frame_complexity(
    features: Mapping[int, ArrayLike],
    read_column: Callable[[int], ArrayLike],
    score: Callable[[int, FrameTransport], float],
    *,
    anchor_index: int,
    cutoffs: Sequence[int],
    min_landmarks: int,
    max_landmarks: int,
    target: float,
    tolerance: float = DEFAULT_TOLERANCE,
) -> TransportSelection:
    """Fit the smallest eligible prefix and lowest passing degree at that prefix.

    Supply nonnegative degree keys and full-rank designs with the same
    training rows, a real overlap column reader, and a nonnegative training
    score (degree, model). The score must use no evaluation labels. Nested
    cutoffs govern acquisition, and models use the largest cutoff. Both
    the training projection tolerance and a score strictly below target
    must hold. No further columns are requested after a prefix passes.

    At the cap, return the eligible fit of lowest score for diagnosis with
    satisfied=False. If no prefix meets the projection tolerance, raise
    RuntimeError. Invalid inputs or scores raise ValueError.
    """
    if (
        not isinstance(features, Mapping)
        or not features
        or any(type(d) is not int or d < 0 for d in features)
    ):
        raise ValueError("expected a nonempty mapping with nonnegative degree keys")
    designs = {d: _features(features[d]) for d in sorted(features)}
    first = next(iter(designs.values()))
    if any(len(x) != len(first) for x in designs.values()):
        raise ValueError("inconsistent feature row counts")
    if not callable(read_column) or not callable(score):
        raise ValueError("expected a column reader and a scoring function")
    if (
        type(min_landmarks) is not int
        or type(max_landmarks) is not int
        or not 1 <= min_landmarks <= max_landmarks <= len(first)
    ):
        raise ValueError("invalid landmark budget range")
    if isinstance(target, bool) or not isinstance(target, Real) or not 0 < target < np.inf:
        raise ValueError("expected a finite positive target")
    cache = {}

    def column(index):
        if index not in cache:
            cache[index] = _real(read_column(index)).copy()
        return cache[index]

    trials = []
    best = None
    ids = (anchor_index,)
    for m in range(min_landmarks, max_landmarks + 1):
        # Reuse the previous pivot sequence and evaluate only the next
        # residual pivot. Never look ahead to a larger prefix.
        prefix = acquire_frame_landmarks(
            first,
            column,
            anchors=ids,
            cutoffs=cutoffs,
            min_landmarks=m,
            max_landmarks=m,
            tolerance=tolerance,
        )
        ids = prefix.indices
        residual = max(prefix.trace[-1].maxima)
        for d, x in designs.items():
            fit = fit_frame_transport(x, prefix.columns, ids, anchor_index)
            value = score(d, fit)
            if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value < np.inf:
                raise ValueError("expected a finite nonnegative training score")
            trials.append(DegreeTrial(m, d, residual, float(value), prefix.satisfied))
            if not prefix.satisfied:
                continue
            if value < target:
                return TransportSelection(fit, d, ids, tuple(cache), True, tuple(trials))
            if best is None or value < best[0]:
                best = value, fit, d, ids
    if best is None:
        raise RuntimeError("no eligible prefix at the landmark cap")
    _, fit, d, used = best
    return TransportSelection(fit, d, used, tuple(cache), False, tuple(trials))
