"""Prefix and degree controls on synthetic orthonormal electronic frames."""

import numpy as np
import pytest

from generaldia import acquire_frame_landmarks, fit_frame_transport, select_frame_complexity

# Each first state shares the anchor plus a private orthogonal direction.
# The second state is constant. Pivots follow decreasing unobserved loss.
LOSSES = np.array([0.10, 0.02, 0, 0.08, 0.001, 0.04])
PIVOTS = (2, 0, 3, 5, 1, 4)
X = np.linspace(-1, 1, len(LOSSES))
DESIGNS = {d: np.vander(X, d + 1, increasing=True) for d in (2, 0, 1)}
GRAM = np.zeros((6, 6, 2, 2))
GRAM[:, :, 0, 0] = np.outer(np.sqrt(1 - LOSSES), np.sqrt(1 - LOSSES)) + np.diag(LOSSES)
GRAM[:, :, 1, 1] = 1
SETTINGS = dict(
    anchor_index=2, cutoffs=(1, 2), min_landmarks=2, max_landmarks=5, tolerance=0.05, target=0.125
)


def test_strict_target_earliest_passing_degree_and_no_lookahead():
    reads = []
    scores = []
    # The reader is allowed to recycle its own buffer.
    buffer = np.empty_like(GRAM[:, 0])

    def read(i):
        assert len(reads) < 4 and i == PIVOTS[len(reads)]
        reads.append(i)
        buffer[:] = GRAM[:, i]
        return buffer

    def score(degree, model):
        assert model.coefficients.shape[0] == degree + 1
        assert model.coefficients.shape[-1] == 2
        scores.append((len(reads), degree))
        if len(reads) == 2:
            return 0.0  # The residual is still too large.
        if len(reads) == 4 and degree >= 1:
            return np.nextafter(SETTINGS["target"], 0)
        return SETTINGS["target"]  # Equality does not qualify.

    chosen = select_frame_complexity(DESIGNS, read, score, **SETTINGS)
    assert chosen.satisfied and chosen.degree == 1
    assert chosen.acquired == chosen.indices == tuple(reads) == PIVOTS[:4]
    assert scores == [(2, 0), (2, 1), (2, 2), (3, 0), (3, 1), (3, 2), (4, 0), (4, 1)]
    assert [(t.count, t.degree) for t in chosen.trials] == scores
    for trial in chosen.trials:
        assert trial.eligible == (trial.count >= 3)
        assert trial.residual == pytest.approx(LOSSES[PIVOTS[trial.count]], abs=1e-13)
    # Rebuild independently from a longer, fixed acquisition after selection.
    full = acquire_frame_landmarks(
        DESIGNS[0],
        lambda i: GRAM[:, i],
        anchors=(2,),
        cutoffs=(1, 2),
        min_landmarks=6,
        max_landmarks=6,
    )
    assert full.indices == PIVOTS
    fixed = fit_frame_transport(DESIGNS[1], full.columns[:, :4], full.indices[:4], 2)
    np.testing.assert_allclose(
        chosen.model.frames(DESIGNS[1]), fixed.frames(DESIGNS[1]), atol=1e-13, rtol=0
    )


def test_fallback_prefers_best_eligible_score_then_earliest_budget_then_degree():
    reads = []

    def read(i):
        reads.append(i)
        return GRAM[:, i]

    def score(degree, model):
        # Budget 2 is ineligible. A tie at budget 4 must not replace budget 3.
        return {2: [0, 0, 0], 3: [0.4, 0.2, 0.2], 4: [0.2, 0.3, 0.3], 5: [0.4, 0.5, 0.6]}[
            len(reads)
        ][degree]

    chosen = select_frame_complexity(DESIGNS, read, score, **SETTINGS)
    assert not chosen.satisfied and chosen.degree == 1
    assert chosen.acquired == tuple(reads) == PIVOTS[:5]
    assert chosen.indices == PIVOTS[:3]
    assert len(chosen.trials) == 12
    fixed = fit_frame_transport(DESIGNS[1], GRAM[:, PIVOTS[:3]], PIVOTS[:3], 2)
    np.testing.assert_allclose(chosen.model.coefficients, fixed.coefficients, atol=1e-13, rtol=0)


def test_nontrivial_lower_cutoff_can_veto_perfect_larger_space_at_cap():
    # These frames differ only through a rotation inside the larger state space.
    frames = np.array([np.eye(2), [[0.8, -0.6], [0.6, 0.8]]])

    def choose(cutoffs, cap):
        return select_frame_complexity(
            {0: np.ones((2, 1))},
            lambda j: frames.swapaxes(1, 2) @ frames[j],
            lambda d, m: 0,
            anchor_index=0,
            cutoffs=cutoffs,
            min_landmarks=1,
            max_landmarks=cap,
            target=0.1,
        )

    assert choose((2,), 1).satisfied
    with pytest.raises(RuntimeError, match="eligible"):
        choose((1, 2), 1)
    result = choose((1, 2), 2)
    assert result.indices == (0, 1) and result.satisfied
    assert result.trials[0].residual == pytest.approx(0.36)


@pytest.mark.parametrize(
    "bad",
    [
        {"features": None},
        {"features": {}},
        {"features": {False: X}},
        {"features": {-1: X}},
        {"features": {1: DESIGNS[1], 0: DESIGNS[0][:-1]}},
        {"features": {1: np.ones((6, 2))}},
        {"read_column": None},
        {"score": None},
        {"target": False},
        {"target": 0},
        {"target": np.nan},
        {"target": np.inf},
        {"target": "1"},
        {"min_landmarks": True},
        {"min_landmarks": 0},
        {"max_landmarks": 3.0},
        {"max_landmarks": 1},
        {"max_landmarks": 7},
        {"cutoffs": (2, 1)},
        {"anchor_index": -1},
        {"tolerance": 0},
    ],
)
def test_invalid_problem_fails_before_acquisition(bad):
    args = dict(
        features=DESIGNS,
        read_column=lambda i: pytest.fail("read before validation"),
        score=lambda d, m: 0,
        **SETTINGS,
    )
    with pytest.raises(ValueError):
        select_frame_complexity(**(args | bad))


@pytest.mark.parametrize("value", [True, None, "0", -0.1, np.nan, np.inf, 1j])
def test_invalid_scores_stop_before_another_column(value):
    reads = []

    def read(i):
        reads.append(i)
        return GRAM[:, i]

    with pytest.raises(ValueError, match="score"):
        select_frame_complexity(DESIGNS, read, lambda d, m: value, **SETTINGS)
    assert tuple(reads) == PIVOTS[:2]
