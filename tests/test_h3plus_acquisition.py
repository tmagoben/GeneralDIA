"""Test training-only landmark decisions in known ambient Hilbert spaces."""

import runpy
from pathlib import Path

import numpy as np
import pytest

from generaldia.h3plus_adaptive import DEFAULT_TOLERANCE, _projection, acquire_landmarks
from generaldia.h3plus_sparse import MIN_AXIS_RATIO

FIX = runpy.run_path(str(Path(__file__).with_name("test_h3plus_transport.py")))
GRID = FIX["GRID"]
XYZ = FIX["positions"](GRID)
N = len(XYZ)


def competing_frames():
    """Row 5 leaves only the three-state span. Row 12 leaves only the six-state span."""
    frames = np.tile(np.eye(7, 6), (N, 1, 1))
    c = np.sqrt(0.75)
    frames[5, 0, 0] = frames[5, 3, 3] = c
    frames[5, 3, 0], frames[5, 0, 3] = 0.5, -0.5
    # Row 12 has a marginally larger score, within the 1e-9 tie tolerance.
    score = 0.25 + 5e-10
    frames[12, 5, 5], frames[12, 6, 5] = np.sqrt(1 - score), np.sqrt(score)
    return frames


def test_pivots_resolve_near_ties_then_switch_cutoffs_without_lookahead():
    gram = FIX["gram"](competing_frames())
    expected = (0, 1, 2, 5, 12)
    calls = []
    scratch = np.empty((N, 6, 6))

    def read(index):
        assert index == expected[len(calls)]
        calls.append(index)
        scratch[:] = gram[:, index]
        return scratch

    result = acquire_landmarks(XYZ, read)
    assert result.satisfied and tuple(calls) == result.indices == expected
    assert [row.next_index for row in result.trace] == [5, 12, None]
    assert [row.worst_three for row in result.trace] == pytest.approx([0.25, 0, 0], abs=1e-12)
    assert [row.worst_six for row in result.trace] == pytest.approx(
        [0.25 + 5e-10, 0.25 + 5e-10, 0], abs=1e-12
    )
    for count, row in enumerate(result.trace, start=3):
        assert row.count == count
        assert row.pairs == sum(N - i for i in range(1, count + 1))
    scratch.fill(0)
    np.testing.assert_array_equal(result.columns, gram[:, expected])
    assert not result.columns.flags.writeable


def test_independent_local_orthogonal_gauges_preserving_cutoffs_keep_decisions():
    frames = competing_frames()
    rng = np.random.default_rng(121)
    gauges = np.zeros((N, 6, 6))
    for block in (slice(0, 3), slice(3, 6)):
        gauges[:, block, block] = np.linalg.qr(rng.normal(size=(N, 3, 3)))[0]
    gauges[::2, :, 0] *= -1
    gauges[1::2, :, 5] *= -1
    for states in (frames, frames @ gauges):
        gram = FIX["gram"](states)
        result = acquire_landmarks(XYZ, lambda j, g=gram: g[:, j])
        assert result.indices == (0, 1, 2, 5, 12)
        assert result.satisfied
        assert result.trace[-1].worst_three < 1e-12
        assert result.trace[-1].worst_six < 1e-12


@pytest.mark.parametrize("k", [3, 6])
def test_raw_residual_bound_against_independent_ambient_projection(k):
    rng = np.random.default_rng(34)
    frames = FIX["polar"](rng.normal(size=(N, 24, k)))
    gram = FIX["gram"](frames)
    ids = [1, 9, 6]
    b, residual = _projection(gram[:, ids], ids)

    # Construct the exact ambient projector without landmark-Gram diagonalization.
    q, _ = np.linalg.qr(np.concatenate(frames[ids], axis=1))
    projected = q @ (q.T @ frames)
    expected = np.linalg.norm(frames - projected, ord=2, axis=(1, 2)) ** 2
    np.testing.assert_allclose(residual, expected, atol=1e-12, rtol=0)
    blocks = b[:, None] @ b[None].swapaxes(-1, -2)
    np.testing.assert_allclose(blocks, FIX["gram"](projected), atol=1e-12, rtol=0)
    error = np.linalg.norm(gram - blocks, ord=2, axis=(-2, -1))
    assert (error <= np.sqrt(np.outer(residual, residual)) + 1e-12).all()
    assert np.max(np.triu(error, 1)) > 0.1


def test_cap_cannot_hide_unresolved_six_state_residual():
    gram = FIX["gram"](competing_frames())
    result = acquire_landmarks(XYZ, lambda i: gram[:, i], max_landmarks=4)
    assert not result.satisfied and result.indices == (0, 1, 2, 5)
    last = result.trace[-1]
    assert last.worst_three < DEFAULT_TOLERANCE < last.worst_six
    assert last.next_index is None


def test_coverage_is_required_even_with_zero_residual():
    anchors = [GRID.index((t, 0, 0)) for t in (-1, 0, 1)]

    def read(_):
        return np.tile(np.eye(6), (N, 1, 1))

    capped = acquire_landmarks(XYZ, read, anchors=anchors, max_landmarks=4)
    assert not capped.satisfied and capped.indices == (*anchors, 0)
    assert capped.trace[-1].axis_ratio < MIN_AXIS_RATIO
    result = acquire_landmarks(XYZ, read, anchors=anchors)
    assert result.satisfied and result.indices == (*anchors, 0, 1)
    assert result.trace[-1].axis_ratio >= MIN_AXIS_RATIO


def test_truncated_direction_at_an_already_selected_row_still_counts():
    frames = np.tile(np.eye(7, 6), (N, 1, 1))
    frames[0, 5, 5], frames[0, 6, 5] = np.cos(1e-5), np.sin(1e-5)
    gram = FIX["gram"](frames)
    result = acquire_landmarks(XYZ, lambda j: gram[:, j], tolerance=2.5e-11, max_landmarks=3)
    # The retained line tilts by roughly 1/3 of the angle, leaving the largest
    # deficit at landmark 0. All unselected rows would pass the tolerance.
    assert not result.satisfied
    assert result.trace[0].worst_six == pytest.approx(4e-10 / 9, abs=1e-13)


@pytest.mark.parametrize(
    "options",
    [{"max_landmarks": cap} for cap in (2, N + 1, 6.0, True)]
    + [{"tolerance": tol} for tol in (False, True, 0, -0.1, 1, np.nan, np.inf, "0.01")]
    + [{"anchors": ids} for ids in ([], [0, 0], [-1], [True], [N])],
)
def test_invalid_controls_precede_expensive_measurements(options):
    with pytest.raises(ValueError):
        acquire_landmarks(XYZ, lambda i: pytest.fail("unexpected read"), **options)


def test_rank_deficient_design_precedes_measurements():
    with pytest.raises(ValueError, match="rank-deficient"):
        acquire_landmarks(XYZ[:20], lambda i: pytest.fail("unexpected read"))


@pytest.mark.parametrize(
    "bad_column",
    [
        np.ones((N, 3, 3)),
        np.ones((N, 6, 6), dtype=complex),
        np.full((N, 6, 6), np.nan),
        np.zeros((N, 6, 6)),
        np.concatenate((np.eye(6)[None], np.ones((N - 1, 6, 6)))),
    ],
)
def test_malformed_overlap_stops_immediately(bad_column):
    def read(i):
        assert i == 0
        return bad_column

    with pytest.raises(ValueError):
        acquire_landmarks(XYZ, read)


def test_reject_asymmetric_landmarks_and_jointly_impossible_projections():
    columns = np.zeros((N, 3, 6, 6))
    columns[np.arange(3), np.arange(3)] = np.eye(6)
    columns[0, 1] = 0.1 * np.eye(6)
    with pytest.raises(ValueError, match="reciprocity"):
        acquire_landmarks(XYZ, lambda j: columns[:, j])
    columns[0, 1] = 0
    # Each column individually contracts. Together they exceed unit projection
    # by less than the shifted compatibility guard, but more than 1e-8.
    columns[3, :2] = np.sqrt(0.5 + 2e-8) * np.eye(6)
    with pytest.raises(ValueError, match="negative projection residual"):
        acquire_landmarks(XYZ, lambda j: columns[:, j])
