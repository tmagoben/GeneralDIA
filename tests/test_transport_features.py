"""Analytic chart derivatives, invariant rigid motions, and singular inputs."""

from functools import partial

import numpy as np
import pytest

from generaldia.electronic_structure.h3plus_ci import h3plus_triangle
from generaldia.h3plus_manifold import _design
from generaldia.transport_features import diatomic_features, triangle_features

TRIANGLES = np.stack(
    [
        h3plus_triangle(0.875),
        h3plus_triangle(0.863, 0.045, 0),
        h3plus_triangle(0.891, 0.0, -0.053),
        h3plus_triangle(0.888, 0.034, -0.048),
    ]
)
DIATOMICS = np.array([[[0, 0, 0], [r, 0, 0]] for r in [0.67, 0.75, 0.91]])
STRETCH = partial(diatomic_features, center=0.75, scale=0.2)
CHARTS = [(triangle_features, TRIANGLES), (STRETCH, DIATOMICS)]


@pytest.mark.parametrize("chart,xyz", CHARTS)
def test_centered_difference_and_linearity_on_and_off_symmetry_axes(chart, xyz):
    rng = np.random.default_rng(501)
    v, w = rng.normal(size=(2, *xyz.shape)) * 0.03
    x, dx = chart(xyz, v)
    assert x.shape == dx.shape == (len(xyz), 30 if chart is triangle_features else 6)
    assert x.dtype == dx.dtype == np.float64
    h = 1e-5
    plus = chart(xyz + h * v, np.zeros_like(v))[0]
    minus = chart(xyz - h * v, np.zeros_like(v))[0]
    np.testing.assert_allclose(dx, (plus - minus) / (2 * h), rtol=2e-8, atol=2e-9)
    linear = chart(xyz, 0.5 * v - w)[1]
    np.testing.assert_allclose(linear, 0.5 * dx - chart(xyz, w)[1], rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("chart,xyz", CHARTS)
def test_rigid_motion_has_zero_derivative_and_fixed_rotation_preserves_jvp(chart, xyz):
    v = np.random.default_rng(202).normal(size=xyz.shape) * 0.07
    translation = np.broadcast_to([0.3, -0.4, 0.8], xyz.shape)
    rotation = np.cross([0.23, -0.13, 0.36], xyz)
    for rigid in (translation, rotation, translation + rotation):
        np.testing.assert_allclose(chart(xyz, rigid)[1], 0, rtol=0, atol=1e-13)
    q = np.linalg.qr(np.random.default_rng(11).normal(size=(3, 3)))[0]
    np.testing.assert_allclose(
        chart(xyz @ q + translation, v @ q), chart(xyz, v), rtol=1e-12, atol=2e-13
    )


def test_triangle_features_use_exact_training_column_order():
    features, rates = triangle_features(TRIANGLES, TRIANGLES)
    np.testing.assert_array_equal(features, _design(TRIANGLES))
    np.testing.assert_array_equal(rates[:, 0], np.zeros(len(TRIANGLES)))
    # Uniform dilation at unit rate differentiates the scaled mean and both E modes.
    np.testing.assert_allclose(rates[:, 10], features[:, 10] + 0.875 / 0.025)
    np.testing.assert_allclose(rates[:, [4, 1]], features[:, [4, 1]], atol=1e-14)


def test_diatomic_features_scale_and_degree_with_integer_inputs():
    x = np.array([[[0, 0, 0], [1, 0, 0]], [[0, 0, 0], [0, 0, 2]]], dtype=np.uint8)
    f, df = diatomic_features(x, x, center=1, scale=2, degree=np.int64(2))
    np.testing.assert_array_equal(f, [[1, 0, 0], [1, 0.5, 0.25]])
    np.testing.assert_array_equal(df, [[0, 0.5, 0], [0, 1, 1]])
    np.testing.assert_array_equal(STRETCH(x, x, degree=0), [np.ones((2, 1)), np.zeros((2, 1))])
    np.testing.assert_array_equal(STRETCH(x[:, ::-1], x[:, ::-1]), STRETCH(x, x))


@pytest.mark.parametrize("chart,xyz", CHARTS)
def test_invalid_inputs_and_overflow_are_rejected(chart, xyz):
    for bad in (xyz[0], xyz[:0], xyz[..., :2], xyz.astype(complex), xyz * np.nan):
        with pytest.raises(ValueError):
            chart(bad, bad)
        with pytest.raises(ValueError):
            chart(xyz, bad)
    with pytest.raises(ValueError, match="distinct"):
        chart(np.zeros_like(xyz), xyz)
    with pytest.raises(ValueError, match="nonfinite"):
        chart(xyz * 1e250, xyz)
    with pytest.raises(ValueError, match="nonempty"):
        chart(xyz, xyz[:1])


def test_collinear_triangle_rejected():
    collinear = np.array([[[0, 0, 0], [1, 0, 0], [2, 0, 0]]])
    with pytest.raises(ValueError, match="nondegenerate"):
        triangle_features(collinear, collinear)


@pytest.mark.parametrize(
    "options",
    [
        {"degree": -1},
        {"degree": True},
        {"degree": 1.5},
        {"scale": 0},
        {"scale": -1},
        {"scale": np.inf},
        {"scale": 1e-300},
        {"center": 0.75j},
        {"center": [0.75]},
        {"center": np.nan},
        {"center": True},
    ],
)
def test_invalid_diatomic_parameters(options):
    with pytest.raises(ValueError):
        STRETCH(DIATOMICS, DIATOMICS, **options)
