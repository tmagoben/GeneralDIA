"""Check the near-boundary loss proxy against analytic and discrete references."""

import numpy as np
import pytest

from generaldia.boundary_stencil import boundary_loss_stencil
from generaldia.transport_stencil import LossStencil, training_loss_stencil


@pytest.mark.parametrize("n", [10, 11, 41])
def test_all_first_two_bands_once_with_original_values_at_grid_centers(n):
    seen = []

    def pair(i, j):
        seen.append((i, j))
        return np.diag(np.cos((i - j) * (i + j + 1) * np.array([1, 2, 3]) / 5000))

    settings = dict(n=n, spacing=0.0125, step=0.006, blocks=((1, 2), (0,)))
    interior = training_loss_stencil(pair, **settings)
    seen.clear()
    centers = np.r_[np.arange(2, n - 2), 0.48, n - 1 - 0.48]
    result = boundary_loss_stencil(pair, **settings, centers=centers)
    assert isinstance(result, LossStencil)
    assert set(seen) == {(i, i + d) for d in (1, 2) for i in range(n - d)}
    assert len(seen) == 2 * n - 3
    for field in ("near", "far", "estimate"):
        a = getattr(result, field)
        assert a.shape == (2, n - 2) and not a.flags.writeable
        np.testing.assert_array_equal(a[:, :-2], getattr(interior, field))


def test_sixth_node_and_both_orientations_with_reusable_input_buffer():
    n = 41
    buf = np.empty((2, 2))
    centers = np.array([39.5, 15.612, 1, 0.5, 39, 23.312, 39.5])

    # The loss in row 0 of a right-going link is p(i). Row 0 after
    # transposition on a left-going link has loss q(j) at its own source.
    def p(x):
        return 0.01 + 0.1 * (x / n) ** 5

    def q(x):
        return 0.002 + 0.005 * (x / n) ** 3

    def pair(i, j):
        d2 = (j - i) ** 2
        buf[:] = [[0, np.sqrt(1 - d2 * p(i))], [np.sqrt(1 - d2 * q(j)), 0]]
        return buf

    result = boundary_loss_stencil(pair, n, spacing=1, step=0.5, blocks=[[0]], centers=centers)
    expected = (p(centers) + q(centers)) / 2
    for field, scale in [(result.near, 1), (result.far, 4), (result.estimate, 0.25)]:
        np.testing.assert_allclose(field[0], expected * scale, atol=5e-14, rtol=0)


@pytest.mark.parametrize("rotate", [False, True])
def test_nonuniform_rotation_matches_exact_signed_losses_at_both_edges(rotate):
    w = np.array([0.7, 1.2, 1.6])
    a = np.array([0.1, 0.04, -0.12])
    h = 0.0125
    centers = np.array([0.48, 1, 1.08, 3.871, 18.822, 37.45, 39, 39.52])
    t = h * centers[:, None]

    def basis(j):
        u = h * j
        phi = u * w + u**2 * a
        m = np.vstack([np.diag(np.cos(phi)), np.diag(np.sin(phi))])
        if rotate:
            c, s = np.cos(j), np.sin(j)
            m[:, 1:] = m[:, 1:] @ [[c, s], [s, -c]]
            m[:, 0] *= (-1) ** j
        return m

    result = boundary_loss_stencil(
        lambda i, j: basis(i).T @ basis(j),
        41,
        spacing=h,
        step=0.006,
        blocks=[(0,), (1, 2)],
        centers=centers,
    )

    def exact(offset):
        delta = offset * (w + 2 * t * a)
        shift = offset**2 * a
        loss = (np.sin(delta + shift) ** 2 + np.sin(-delta + shift) ** 2) / 2
        return np.stack([loss[:, 0], loss[:, 1:].mean(axis=1)])

    np.testing.assert_allclose(result.near, exact(h), atol=2e-14, rtol=0)
    np.testing.assert_allclose(result.far, exact(2 * h), atol=1e-13, rtol=0)
    np.testing.assert_allclose(result.estimate, exact(0.006), atol=1e-11, rtol=0)


@pytest.mark.parametrize(
    "options",
    [
        {"n": 9},
        {"n": 12.0},
        {"n": False},
        {"spacing": np.inf},
        {"spacing": "2"},
        {"step": False},
        {"step": 0},
        {"step": np.nan},
        {"step": np.inf},
        {"step": 1.1},
        {"step": 1e-300},
        {"blocks": [[]]},
        {"blocks": None},
        {"blocks": [[1], [1]]},
        {"blocks": [[True]]},
        {"centers": [0.49]},
        {"centers": [8.51]},
        {"centers": np.nan},
        {"centers": [np.inf]},
        {"centers": [2j]},
        {"centers": ["5"]},
        {"centers": [[5.2]]},
        {"centers": 5.2},
        {"centers": []},
        {"centers": [False]},
    ],
)
def test_invalid_controls_before_pair_requests(options):
    settings = dict(n=10, step=0.5, spacing=1, blocks=[[0]], centers=[0.5, 8.5])
    with pytest.raises(ValueError):
        boundary_loss_stencil(lambda *_: pytest.fail("unexpected read"), **{**settings, **options})


@pytest.mark.parametrize("position", [(0, 1), (1, 2), (8, 9), (0, 2)])
@pytest.mark.parametrize("bad", [np.eye(2) * 1.01, np.eye(2) * np.nan, np.eye(3), np.eye(2) * 1j])
def test_checks_include_outermost_links(position, bad):
    with pytest.raises(ValueError):
        boundary_loss_stencil(
            lambda i, j: bad if (i, j) == position else np.eye(2),
            10,
            spacing=1,
            step=0.5,
            blocks=((1,),),
            centers=[0.5],
        )


def test_boundary_extrapolation_rejects_unphysical_loss():
    # The near-band loss is one half at index 1 only. At index 0.5 its
    # extrapolation exceeds one even though every overlap is contractive.
    with pytest.raises(ValueError, match="interpolated"):
        boundary_loss_stencil(
            lambda i, j: np.eye(2) * (i != 0 or j != 1),
            10,
            spacing=1,
            step=0.5,
            blocks=((0,),),
            centers=[0.5],
        )

    # At the first grid index the near loss vanishes, whereas the far
    # loss stays positive. The negative short-step extrapolation is invalid.
    def pair(i, j):
        if j - i == 2:
            return np.eye(2) * np.sqrt(1 - 0.1)
        return np.eye(2) * np.sqrt(1 - (0.0 if i < 2 else 0.05))

    with pytest.raises(ValueError, match="negative extrapolated"):
        boundary_loss_stencil(pair, 10, spacing=1, step=0.5, blocks=[[0]], centers=[1])
