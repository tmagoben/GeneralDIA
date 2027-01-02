"""Physical geometry, label symmetries and signed Cartesian tangents for BeH2."""

import numpy as np
import pytest

from generaldia.beh2_coordinates import beh2_geometry, beh2_jacobian

SHAPES = [(0, 0, 0), (0.07, -0.08, 0), (-0.12, 0.03, -0.48), (0.05, -0.1, 0.9)]


def test_linear_reference_and_positive_bend_direction():
    np.testing.assert_array_equal(beh2_geometry(0, 0, 0), [[0, 0, 0], [0, 0, -1.33], [0, 0, 1.33]])
    np.testing.assert_array_equal(
        beh2_jacobian(0, 0, np.array(0.0))[2],
        [[0, 0, 0], [0.665, 0, 0], [0.665, 0, 0]],
    )
    q = beh2_geometry(0, 0, np.pi / 2, reference=np.sqrt(2))
    np.testing.assert_allclose(q, [[0, 0, 0], [1, 0, -1], [1, 0, 1]], rtol=0, atol=1e-15)


@pytest.mark.parametrize("s,a,b", SHAPES)
def test_geometry_and_label_symmetries(s, a, b):
    r = 1.51
    p = beh2_geometry(s, a, b, reference=r)
    assert p.shape == (3, 3) and p.dtype == np.float64
    np.testing.assert_array_equal(p[0], 0)
    np.testing.assert_array_equal(p[:, 1], 0)
    assert p[1, 2] < 0 < p[2, 2]
    np.testing.assert_array_equal(np.sign(p[1:, 0]), np.sign(b))
    u, v = p[1:] - p[0]
    d1, d2 = np.linalg.norm([u, v], axis=1)
    np.testing.assert_allclose([d1, d2], [r + s + a, r + s - a], rtol=0, atol=2e-15)
    angle = np.arctan2(np.linalg.norm(np.cross(u, v)), u @ v)
    assert angle == pytest.approx(np.pi - abs(b), abs=2e-15)
    assert np.linalg.norm(u - v) == pytest.approx(
        np.sqrt(d1**2 + d2**2 + 2 * d1 * d2 * np.cos(b)), abs=2e-15
    )
    np.testing.assert_array_equal(beh2_geometry(s, a, -b, reference=r), p * [-1, 1, 1])
    np.testing.assert_array_equal(beh2_geometry(s, -a, b, reference=r), p[[0, 2, 1]] * [1, 1, -1])


@pytest.mark.parametrize("q", SHAPES)
def test_jacobian_recovers_bond_rates_and_all_cartesian_tangents(q):
    r = 1.47
    xyz = beh2_geometry(*q, reference=r)
    jac = beh2_jacobian(*q, reference=r)
    assert jac.shape == (3, 3, 3) and jac.dtype == np.float64
    np.testing.assert_array_equal(jac[:, 0], 0)
    np.testing.assert_array_equal(jac[:, :, 1], 0)
    directions = xyz[1:] / np.linalg.norm(xyz[1:], axis=-1, keepdims=True)
    rates = np.sum(jac[:, 1:] * directions, axis=-1)
    np.testing.assert_allclose(rates, [[1, 1], [1, -1], [0, 0]], atol=2e-15, rtol=0)
    # Project away every rigid translation and rotation, including at linearity.
    translations = np.broadcast_to(np.eye(3)[:, None, :], jac.shape)
    rigid = np.concatenate([translations, np.cross(translations, xyz)]).reshape(6, 9)
    internal = jac.reshape(3, 9) @ (np.eye(9) - np.linalg.pinv(rigid) @ rigid)
    assert np.linalg.matrix_rank(internal, tol=1e-9) == 3
    h = 1e-5
    for v in [*np.eye(3), np.array([0.45, -0.67, 0.84])]:
        plus = beh2_geometry(*(q + h * v), reference=r)
        minus = beh2_geometry(*(q - h * v), reference=r)
        np.testing.assert_allclose(
            np.tensordot(v, jac, axes=1), (plus - minus) / (2 * h), atol=1e-10, rtol=0
        )


@pytest.mark.parametrize("function", [beh2_geometry, beh2_jacobian])
def test_reject_non_scalars_invalid_charts_and_overflow(function):
    args = dict(symmetric=0.04, asymmetric=-0.02, bend=0.17, reference=1.3)
    for key in args:
        for value in [
            True,
            np.bool_(False),
            [1],
            np.zeros((1, 1)),
            None,
            "1",
            1j,
            np.nan,
            np.inf,
            -np.inf,
        ]:
            with pytest.raises(ValueError):
                function(**(args | {key: value}))
    for overrides in [
        {"reference": 0},
        {"reference": -0.01},
        {"symmetric": -1.3},
        {"asymmetric": 1.34},
        {"asymmetric": -1.35},
        {"bend": np.pi},
        {"bend": -np.pi},
        {"bend": 2 * np.pi},
        {"reference": 1e308, "symmetric": 1e308},
        {"asymmetric": 1e308, "reference": 1.3e308},
    ]:
        with pytest.raises(ValueError):
            function(**(args | overrides))
