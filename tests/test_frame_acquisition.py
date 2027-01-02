"""Generic cutoff, coverage and boundary cases beyond the fixed H3+ policy."""

import numpy as np
import pytest

from generaldia.frame_acquisition import acquire_frame_landmarks


def test_one_geometry_needs_no_pairs_or_coverage_callback():
    design = acquire_frame_landmarks(
        [[1]], lambda _: [[[1]]], anchors=[0], cutoffs=[1], max_landmarks=1
    )
    assert design.satisfied and design.indices == (0,)
    (step,) = design.trace
    assert step.pairs == 0 and step.maxima == (0.0,) and step.coverage == 1.0


def test_single_cutoff_accepts_exact_threshold_in_both_local_signs():
    # Both unmeasured states project onto the anchor with squared norm 1/4.
    states = np.array([[0.5, np.sqrt(0.75)], [-0.5, np.sqrt(0.75)], [1.0, 0.0]])
    gram = (states @ states.T)[:, :, None, None]
    for tolerance, expected in [(0.75, (2,)), (np.nextafter(0.75, 0), (2, 0))]:
        design = acquire_frame_landmarks(
            np.ones((3, 1)),
            lambda i: gram[:, i],
            anchors=[2],
            cutoffs=[1],
            max_landmarks=2,
            tolerance=tolerance,
        )
        assert design.satisfied and design.indices == expected
        assert design.trace[0].maxima == (0.75,)


def test_three_nested_cutoffs_can_each_decide_the_next_pivot():
    # A rotation across each distinct cutoff changes only that subspace.
    frames = np.tile(np.eye(5), (4, 1, 1))
    for row, k, loss in [(1, 2, 0.64), (2, 1, 0.36), (3, 4, 0.25)]:
        c, s = np.sqrt(1 - loss), np.sqrt(loss)
        frames[row, k - 1 : k + 1, k - 1 : k + 1] = [[c, -s], [s, c]]
    frames = frames[:, :, :4]
    design = acquire_frame_landmarks(
        np.ones((4, 1)),
        lambda i: frames.swapaxes(1, 2) @ frames[i],
        anchors=[0],
        cutoffs=[1, 2, 4],
        max_landmarks=4,
    )
    assert design.satisfied and design.indices == (0, 1, 2, 3)
    np.testing.assert_allclose(
        [step.maxima for step in design.trace],
        [[0.36, 0.64, 0.25], [0.36, 0, 0.25], [0, 0, 0.25], [0, 0, 0]],
        atol=1e-13,
        rtol=0,
    )


def test_custom_coverage_sees_ordered_prefixes_and_accepts_equal_threshold():
    prefixes = []

    def coverage(ids):
        prefixes.append(ids)
        return len(ids) / 4

    design = acquire_frame_landmarks(
        np.ones((4, 1)),
        lambda _: np.ones((4, 1, 1)),
        anchors=[3, 1],
        cutoffs=[1],
        max_landmarks=4,
        coverage=coverage,
        minimum_coverage=0.75,
    )
    assert prefixes == [(3, 1), (3, 1, 0)]
    assert design.satisfied and design.indices == prefixes[-1]
    assert [step.coverage for step in design.trace] == [0.5, 0.75]


def test_fixed_budgets_preserve_pivots_after_residual_threshold_and_break_near_ties():
    # All vectors share the anchor direction with independent orthogonal remainders.
    # Row 3 exceeds row 1 by less than the pivot tie tolerance.
    loss = np.array([0, 1e-6, 1e-5, 1e-6 + 5e-10, 0.01, 1.8e-5, 0.001, 2e-6, 1.3e-5, 1.1e-5])
    gram = np.outer(np.sqrt(1 - loss), np.sqrt(1 - loss)) + np.diag(loss)

    def acquire(minimum=None, cap=10):
        calls = []

        def read(i):
            calls.append(i)
            return gram[:, i, None, None]

        result = acquire_frame_landmarks(
            np.ones((len(loss), 1)),
            read,
            anchors=[0],
            cutoffs=[1],
            min_landmarks=minimum,
            max_landmarks=cap,
        )
        assert tuple(calls) == result.indices
        assert result.trace[-1].next_index is None
        return result

    full = acquire(10)
    assert full.satisfied and full.indices == (0, 4, 6, 5, 8, 9, 2, 7, 1, 3)
    assert acquire().indices == acquire(2).indices == full.indices[:3]
    assert acquire(5).indices == full.indices[:5]
    for count in (2, 3, 5, 6, 7, 8, 9):
        fixed = acquire(count, count)
        assert fixed.satisfied == (count >= 3)
        assert fixed.indices == full.indices[:count]
        assert fixed.trace[:-1] == full.trace[: count - 1]
        np.testing.assert_array_equal(fixed.columns, full.columns[:, :count])


@pytest.mark.parametrize("minimum", [False, True, 0, 1, 4, 2.0, "2", np.nan])
def test_invalid_minimum_precedes_measurements(minimum):
    with pytest.raises(ValueError, match="minimum landmark"):
        acquire_frame_landmarks(
            np.ones((4, 1)),
            lambda _: pytest.fail("unexpected read"),
            anchors=[0, 2],
            cutoffs=[1],
            min_landmarks=minimum,
            max_landmarks=3,
        )


def test_missing_column_reader_is_a_validation_error():
    with pytest.raises(ValueError, match="callable"):
        acquire_frame_landmarks([[1]], None, anchors=[0], cutoffs=[1], max_landmarks=1)


@pytest.mark.parametrize("cutoffs", [1, [], [0], [-1], [True], [1.0], [1, 1], [2, 1], [1, 3, 2]])
def test_malformed_cutoffs_fail_before_reading(cutoffs):
    with pytest.raises(ValueError, match="cutoff"):
        acquire_frame_landmarks(
            [[1]],
            lambda _: pytest.fail("unexpected read"),
            anchors=[0],
            cutoffs=cutoffs,
            max_landmarks=1,
        )


@pytest.mark.parametrize(
    "coverage,minimum",
    [(None, 0.5), (0.5, 0.0)] + [(len, x) for x in (-0.1, 1.01, np.nan, np.inf, True, "0")],
)
def test_malformed_coverage_controls_fail_before_reading(coverage, minimum):
    with pytest.raises(ValueError, match="coverage"):
        acquire_frame_landmarks(
            [[1]],
            lambda _: pytest.fail("unexpected read"),
            anchors=[0],
            cutoffs=[1],
            max_landmarks=1,
            coverage=coverage,
            minimum_coverage=minimum,
        )


@pytest.mark.parametrize("score", [-0.01, 1.01, np.nan, np.inf, True, None, "0.5"])
def test_invalid_coverage_score_stops_before_a_second_measurement(score):
    def read(i):
        assert i == 0
        return np.eye(2)[:, i, None, None]

    with pytest.raises(ValueError, match="coverage"):
        acquire_frame_landmarks(
            [[1], [1]], read, anchors=[0], cutoffs=[1], max_landmarks=2, coverage=lambda _: score
        )
