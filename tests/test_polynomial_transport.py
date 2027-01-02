"""Chebyshev transport derivatives and invariance to a linear change of basis."""

from functools import partial

import numpy as np
import pytest

import generaldia as gd
from generaldia.polynomial_transport import chebyshev_features

chart = partial(chebyshev_features, center=1.6, scale=0.25)


def test_derivatives_at_and_near_endpoints():
    z = np.array([-1, -0.99999, -0.45, 0, 0.8, 0.99999, 1])
    r = 1.6 + z * 0.25
    x, dx = chart(r, degree=np.int64(13))
    np.testing.assert_allclose(x, np.polynomial.chebyshev.chebvander(z, 13), atol=1e-13)
    j = np.arange(14)
    np.testing.assert_allclose(dx[-1], 4 * j**2)
    np.testing.assert_allclose(dx[0], (-1) ** (j + 1) * 4 * j**2)
    h = 2e-7
    diff = (chart(r + h, degree=13)[0] - chart(r - h, degree=13)[0]) / (2 * h)
    np.testing.assert_allclose(dx, diff, atol=1e-8, rtol=2e-8)
    np.testing.assert_array_equal(chart([1, 2], degree=0), [np.ones((2, 1)), np.zeros((2, 1))])


@pytest.mark.parametrize("degree", [5, 9])
def test_fit_agrees_with_monomials_on_unseen_lengths(degree):
    train = np.linspace(1.35, 1.85, 41)
    query = np.array([1.355, 1.411, 1.605, 1.727, 1.844])
    theta = (train - 1.6)[:, None] * np.array([1.25, 1.75])
    ids = [20, 0, 40]
    overlaps = np.cos(theta[:, None, :] - theta[ids])[:, :, None, :] * np.eye(2)
    axis = np.array([[0, 0, -0.5], [0, 0, 0.5]])

    def monomials(r):
        xyz = r[:, None, None] * axis
        return gd.diatomic_features(
            xyz, np.broadcast_to(axis, xyz.shape), center=1.6, scale=0.25, degree=degree
        )

    def predict(features):
        fit = gd.fit_frame_transport(features(train)[0], overlaps, ids, 20)
        x, dx = features(query)
        states = np.tile([0.6, 0.8], (len(x), 1))
        frame = fit.frames(x)
        links = frame[:-1].swapaxes(1, 2) @ frame[1:]
        return links, fit.loss_rate(x, dx, states)

    chebyshev = partial(chart, degree=degree)
    assert np.linalg.cond(chebyshev(train)[0]) < np.linalg.cond(monomials(train)[0])
    for a, b in zip(predict(chebyshev), predict(monomials), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-11, rtol=1e-11)


def test_invalid_inputs_and_overflow():
    for bad in ([], 1.0, [[1]], [np.inf], [np.nan], [1j], [1e300]):
        with pytest.raises(ValueError):
            chart(bad, degree=3)
    for key, invalid in {
        "center": ([1], True, np.inf),
        "scale": (0, -1, [2], np.nan, 1e-300),
        "degree": (-1, True, 2.0),
    }.items():
        for value in invalid:
            with pytest.raises(ValueError):
                chebyshev_features(
                    [1.5], **({"center": 1.6, "scale": 0.25, "degree": 5} | {key: value})
                )
