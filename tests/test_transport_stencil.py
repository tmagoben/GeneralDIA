"""Uniform-grid training proxy, orientation, basis changes and measurement budget."""

import numpy as np
import pytest

from generaldia.transport_stencil import LossStencil, training_loss_stencil


@pytest.mark.parametrize("n", [5, 6, 7, 41])
def test_only_required_unordered_pairs_are_read(n):
    seen = []

    def read(i, j):
        seen.append((i, j))
        return np.eye(3)

    result = training_loss_stencil(read, n, spacing=1, step=0.4, blocks=((0,), (1, 2)))
    expected = {
        tuple(sorted((i, i + offset))) for i in range(2, n - 2) for offset in (-2, -1, 1, 2)
    }
    assert set(seen) == expected
    assert len(seen) == (2 * n - 5 if n > 5 else 4)
    assert isinstance(result, LossStencil)
    for a in result.near, result.far, result.estimate:
        assert a.shape == (2, n - 4) and not a.flags.writeable
        np.testing.assert_array_equal(a, 0)


def test_asymmetric_overlap_uses_rows_of_source_and_columns_of_target():
    # For center c the +h overlap contributes a loss proportional to c+1,
    # while the -h link is transposed and contributes a loss proportional to 3c.
    def pair(i, j):
        a = (j - i) ** 2 / 1000
        return np.array([[0, np.sqrt(1 - a * (i + 1))], [np.sqrt(1 - 3 * a * j), 0]])

    d = training_loss_stencil(pair, 11, spacing=0.5, step=0.2, blocks=((0,),))
    c = np.arange(2, 9)
    expected = ((c + 1 + 3 * c) / 2000)[None, :]
    for a, factor in [(d.near, 1), (d.far, 4), (d.estimate, 0.16)]:
        np.testing.assert_allclose(a, factor * expected, rtol=0, atol=1e-15)


def rotors(h, rotate):
    # Three independent orthonormal vectors rotating at different rates.
    q = np.arange(9)[:, None] * h * np.array([1, 2, 3])
    frames = np.zeros((len(q), 6, 3))
    i = np.arange(3)
    frames[:, i, i] = np.cos(q)
    frames[:, i + 3, i] = np.sin(q)
    if rotate:
        for j, f in enumerate(frames):
            a, b = np.cos(j), np.sin(j)
            f[:, 0] *= (-1) ** j
            f[:, 1:] = f[:, 1:] @ np.array([[a, b], [b, -a]])
    return lambda i, j: frames[i].T @ frames[j]


def test_rotations_and_reflections_within_each_block_leave_losses_unchanged():
    h = 0.08
    for rotate in (False, True):
        d = training_loss_stencil(rotors(h, rotate), 9, spacing=h, step=h, blocks=((0,), (2, 1)))
        np.testing.assert_array_equal(d.near, d.estimate)
        for a, step in [(d.near, h), (d.far, 2 * h)]:
            values = np.sin(step * np.arange(1, 4)) ** 2
            expected = np.array([values[0], np.mean(values[1:])])
            np.testing.assert_allclose(a, np.tile(expected[:, None], (1, 5)), rtol=0, atol=1e-14)


def test_sixth_order_absolute_accuracy_for_shorter_step():
    errors = []
    for h in (0.1, 0.05, 0.025):
        d = training_loss_stencil(rotors(h, False), 9, spacing=h, step=h / 2, blocks=((0,),))
        errors.append(abs(d.estimate[0, 2] - np.sin(h / 2) ** 2))
    np.testing.assert_allclose(np.divide(errors[:-1], errors[1:]), 64, rtol=0.004)


@pytest.mark.parametrize(
    "options",
    [
        {"n": 4},
        {"n": 5.0},
        {"n": True},
        {"spacing": 0},
        {"spacing": False},
        {"spacing": np.inf},
        {"step": 0},
        {"step": 1.1},
        {"step": np.nan},
        {"step": 1j},
        {"step": "1"},
        {"step": 1e-300},
        {"blocks": None},
        {"blocks": ()},
        {"blocks": (0,)},
        {"blocks": ((),)},
        {"blocks": ((0, 0),)},
        {"blocks": ((1, 0), (0, 1))},
        {"blocks": ((False,),)},
        {"blocks": ((-1,),)},
        {"blocks": ((1.0,),)},
    ],
)
def test_bad_controls_do_not_incur_pair_cost(options):
    kwargs = {"n": 9, "spacing": 1, "step": 0.5, "blocks": ((0,),)}
    with pytest.raises(ValueError):
        training_loss_stencil(
            lambda *_: pytest.fail("unexpected pair read"), **{**kwargs, **options}
        )


@pytest.mark.parametrize(
    "bad",
    [
        np.ones((2, 1)),
        np.zeros((3, 3)),
        np.array([]),
        np.eye(2) * 1j,
        np.eye(2) * np.nan,
        np.eye(2) * 1.01,
        np.full((2, 2), 0.6),
    ],
)
def test_invalid_or_inconsistent_overlaps(bad):
    pairs = iter([np.eye(2), bad])
    with pytest.raises(ValueError):
        training_loss_stencil(lambda *_: next(pairs), 5, spacing=1, step=0.4, blocks=((0,),))


def test_reject_invalid_indices_and_unphysical_extrapolation():
    with pytest.raises(ValueError, match="out of range"):
        training_loss_stencil(lambda *_: np.eye(2), 5, spacing=1, step=0.4, blocks=((2,),))
    with pytest.raises(ValueError, match="negative extrapolated"):
        training_loss_stencil(
            lambda i, j: np.eye(2) * (j - i == 1), 5, spacing=1, step=0.4, blocks=((0,),)
        )
