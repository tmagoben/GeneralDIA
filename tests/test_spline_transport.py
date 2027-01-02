"""Analytic and independent numerical checks for localized transport features."""

from functools import partial

import numpy as np
import pytest

from generaldia.frame_transport import fit_frame_transport
from generaldia.spline_transport import spline_features

chart = partial(spline_features, lower=1.35, upper=1.85)


@pytest.mark.optional
@pytest.mark.parametrize("degree,intervals", [(2, 1), (3, 10), (5, 4), (7, 5), (11, 8)])
def test_scipy_reference_including_knots_and_unsorted_queries(degree, intervals):
    scipy = pytest.importorskip("scipy.interpolate")
    grid = np.linspace(1.35, 1.85, intervals + 1)
    knots = np.pad(grid, degree, mode="edge")
    expected = scipy.BSpline(knots, np.eye(degree + intervals), degree, extrapolate=False)
    r = np.r_[1.455, 1.3501, grid[::-1], 1.844, 1.455]
    x, dx = chart(r, degree=np.int64(degree), intervals=np.int32(intervals))
    np.testing.assert_allclose(x, expected(r), rtol=0, atol=1e-14)
    np.testing.assert_allclose(dx, expected(r, 1), rtol=0, atol=1e-12)


@pytest.mark.parametrize("degree", [2, 5, 7])
def test_support_partition_clamping_and_continuity(degree):
    intervals = 8
    grid = np.linspace(1.35, 1.85, intervals + 1)
    r = np.linspace(grid[0], grid[-1], 129)
    x, dx = chart(r, degree=degree, intervals=intervals)
    assert x.shape == dx.shape == (len(r), degree + intervals)
    assert x.min() >= 0
    assert np.count_nonzero(x, axis=1).max() == degree + 1
    np.testing.assert_allclose(x.sum(axis=1), 1, rtol=0, atol=2e-15)
    np.testing.assert_allclose(dx.sum(axis=1), 0, rtol=0, atol=2e-14)
    eye = np.eye(degree + intervals)
    np.testing.assert_array_equal(x[[0, -1]], eye[[0, -1]])
    slope = degree * intervals / (grid[-1] - grid[0])
    np.testing.assert_allclose(dx[[0, -1]], slope * (eye[[1, -1]] - eye[[0, -2]]))

    # At each internal knot, both one-sided limits must give the same rate.
    knots = grid[1:-1]
    at_knot = chart(knots, degree=degree, intervals=intervals)
    for side in [-np.inf, np.inf]:
        limit = chart(np.nextafter(knots, side), degree=degree, intervals=intervals)
        np.testing.assert_allclose(limit[0], at_knot[0], atol=3e-14, rtol=0)
        np.testing.assert_allclose(limit[1], at_knot[1], atol=3e-12, rtol=0)


def test_piecewise_polynomial_reproduction_with_a_local_change_in_curvature():
    # A truncated cubic is C² across the central knot, with distinct cubics on each side.
    def polynomial(r):
        u = r - 1.6
        positive = np.maximum(u, 0)
        return 2 * u**3 - u + 5 * positive**3, 6 * u**2 - 1 + 15 * positive**2

    design = partial(chart, degree=3, intervals=4)
    train = np.linspace(1.35, 1.85, 41)
    coefficients = np.linalg.lstsq(design(train)[0], polynomial(train)[0], rcond=None)[0]
    unseen = np.linspace(1.35, 1.85, 99)
    for matrix, expected in zip(design(unseen), polynomial(unseen), strict=True):
        np.testing.assert_allclose(matrix @ coefficients, expected, atol=1e-13, rtol=0)


def test_transport_fit_recovers_rotor_loss_on_both_edges_and_across_knots():
    train = np.linspace(1.35, 1.85, 41)
    design = partial(chart, degree=7, intervals=5)
    speed = np.array([1.2, 1.7])
    theta = (train - 1.6)[:, None] * speed
    ids = [20, 0, 40]
    overlaps = np.cos(theta[:, None] - theta[ids])[:, :, None, :] * np.eye(2)
    model = fit_frame_transport(design(train)[0], overlaps, ids, 20)
    r = np.array([1.35, 1.356, 1.44999, 1.45, 1.45001, 1.782, 1.844, 1.85])
    x, dx = design(r)
    rates = model.subspace_loss_rate(x, dx, np.tile(np.eye(2), (len(r), 1, 1)))
    np.testing.assert_allclose(rates, np.mean(speed**2), atol=1e-8, rtol=0)
    frame = model.frames(x)
    links = frame[:-1].swapaxes(1, 2) @ frame[1:]
    truth = np.cos(np.diff(r)[:, None] * speed)[:, None, :] * np.eye(2)
    np.testing.assert_allclose(links, truth, atol=1e-10, rtol=0)


def test_roundoff_clamps_and_larger_excursions_raise():
    bounds = np.array([1.35, 1.85])
    query = np.nextafter(bounds, [-np.inf, np.inf])
    design = partial(chart, degree=3, intervals=5)
    np.testing.assert_array_equal(design(query), design(bounds))
    for out in (1.35 - 1e-12, 1.85 + 1e-12):
        with pytest.raises(ValueError, match="domain"):
            design([1.5, out])


def test_invalid_arguments_and_nonfinite_derivatives():
    options = dict(lengths=[1.52], lower=1.35, upper=1.85, degree=3, intervals=5)
    for key, bad in {
        "lengths": ([], 1.5, [[1.5]], [1.5j], [True], [np.nan], [np.inf]),
        "lower": (1.85, 2, [1.35], np.nan, True),
        "upper": (1.35, 1, [1.85], np.inf, 2j),
        "degree": (-1, 0, 1, 3.0, True),
        "intervals": (-2, 0, 5.0, True),
    }.items():
        for value in bad:
            with pytest.raises(ValueError):
                spline_features(**(options | {key: value}))
    with pytest.raises(ValueError, match="nonfinite"):
        spline_features([0], lower=0, upper=1e-308, degree=2, intervals=5)
