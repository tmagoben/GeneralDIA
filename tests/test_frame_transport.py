"""Independent checks of directional loss for generic real electronic frames."""

import numpy as np
import pytest

from generaldia.frame_transport import FrameTransport, fit_frame_transport


def chart(q):
    return np.stack((np.cos(q), np.sin(q), np.cos(2 * q), np.sin(2 * q)), axis=-1)


def tangent(q):
    return np.stack((-np.sin(q), np.cos(q), -2 * np.sin(2 * q), 2 * np.cos(2 * q)), axis=-1)


def two_rotors(stretch):
    # The first state rotates in plane 0,1 and the second twice as fast in plane 2,3.
    # Right multiplication by a symmetric positive H leaves the polar frame unchanged.
    coeff = np.zeros((4, 4, 2))
    coeff[np.arange(4), np.arange(4), [0, 0, 1, 1]] = 1
    return FrameTransport(coeff @ stretch, 1.0, 1.0)


@pytest.mark.parametrize("stretch", [np.eye(2), np.array([[2.1, -0.4], [-0.4, 1.2]])])
def test_exact_rates_with_repeated_or_mixed_singular_vectors(stretch):
    model = two_rotors(stretch)
    q = np.array([-0.5, 0.0, 0.14, 0.7])
    c = np.array([[1, 0], [0, 1], [0.6, -0.8], [-0.8, -0.6]])
    expected = c[:, 0] ** 2 + 4 * c[:, 1] ** 2
    for speed in (1, -1, 0, -2.5):
        g = model.loss_rate(chart(q), speed * tangent(q), c)
        np.testing.assert_allclose(g, speed**2 * expected, atol=1e-13, rtol=1e-13)

    # For these curves the exact loss is c0² sin²(h) + c1² sin²(2h).
    # Dividing by h² gives a second-order error on this symmetric example.
    source = model.frames(chart(q)) @ c[:, :, None]
    errors = []
    for h in (0.08, 0.04, 0.02):
        projection = model.frames(chart(q + h)).swapaxes(1, 2) @ source
        loss = 1 - np.sum(projection**2, axis=(1, 2))
        exact = c**2 @ (np.sin([h, 2 * h]) ** 2)
        np.testing.assert_allclose(loss, exact, atol=1e-14, rtol=1e-13)
        errors.append(expected - loss / h**2)
    np.testing.assert_allclose(np.array(errors[:-1]) / errors[1:], 4.0, rtol=0.003)


def test_projector_difference_and_moving_gauge_with_reflection():
    rng = np.random.default_rng(690)
    a, da = rng.normal(size=(2, 9, 4))
    value, direction = [[1, 0]], [[0, 1]]
    c = np.array([[0.5, -0.5, 0.5, 0.5]])
    model = FrameTransport(np.stack((a, da)), 1.0, 1.0)
    rate = model.loss_rate(value, direction, c)

    def projector(raw):
        return raw @ np.linalg.solve(raw.T @ raw, raw.T)

    # Use a Gram solve for the projector and a symmetric inverse root for the source.
    eig, u = np.linalg.eigh(a.T @ a)
    source = a @ (u / np.sqrt(eig)) @ u.T @ c.T
    h = 1e-5
    dp = (projector(a + h * da) - projector(a - h * da)) / (2 * h)
    assert rate[0] == pytest.approx(np.linalg.norm(dp @ source) ** 2, rel=1e-8)
    assert rate[0] > 1e-3

    # U(s) = U0 exp(s Omega). Only the horizontal part of the tangent contributes.
    u0 = np.linalg.qr(rng.normal(size=(4, 4)))[0]
    u0[:, 0] *= -np.sign(np.linalg.det(u0))
    m = rng.normal(size=(4, 4))
    vertical = a @ u0 @ (m - m.T)
    moving = FrameTransport(np.stack((a @ u0, da @ u0 + vertical)), 1.0, 1.0)
    np.testing.assert_allclose(
        moving.loss_rate(value, direction, c @ u0), rate, atol=1e-13, rtol=1e-13
    )
    pure = FrameTransport(np.stack((a @ u0, vertical)), 1.0, 1.0)
    assert pure.loss_rate(value, direction, c @ u0)[0] < 1e-24


def test_square_frame_cannot_leak_at_the_accepted_singular_value_boundary():
    raw = np.stack((0.85 * np.eye(2), [[1, 2], [3, 4]]))
    model = FrameTransport(raw, 1.0, 0.85)
    raw[:] = 0
    assert not model.coefficients.flags.writeable
    rate = model.loss_rate([[1, 0]], [[0, 1]], [[0.6, 0.8]])
    np.testing.assert_allclose(rate, [0.0], atol=1e-24)
    with pytest.raises(ValueError, match="conditioned"):
        model.frames([[0.999, 0]])


@pytest.mark.parametrize("k", [1, 2, 4, 7])
def test_fit_recovers_known_links_and_rates_with_per_frame_electronic_gauges(k):
    q = np.linspace(-0.34, 0.34, 11)
    frames = np.tile(np.eye(k + 1, k), (len(q), 1, 1))
    frames[:, 0, 0], frames[:, k, 0] = np.cos(q), np.sin(q)
    rng = np.random.default_rng(124)
    gauges = np.linalg.qr(rng.normal(size=(len(q), k, k)))[0]
    gauges[::2, :, 0] *= -1
    frames = frames @ gauges
    ids, anchor = [10, 5, 0], 5
    observed = frames[:, None].swapaxes(-1, -2) @ frames[None, ids]
    features = np.column_stack((np.ones_like(q), np.cos(q), np.sin(q)))
    fit = fit_frame_transport(features, observed, ids, anchor)
    assert fit.coefficients.shape == (3, k + 1, k)
    assert fit.minimum_anchor_singular == pytest.approx(np.cos(0.34))
    assert fit.retained_condition >= 1

    x = np.array([-0.213, 0.127, 0.319])
    pred = np.column_stack((np.ones_like(x), np.cos(x), np.sin(x)))
    dx = np.column_stack((np.zeros_like(x), -np.sin(x), np.cos(x)))
    f = fit.frames(pred)
    gram = f[:, None].swapaxes(-1, -2) @ f[None]
    exact = np.tile(np.eye(k), (len(x), len(x), 1, 1))
    exact[:, :, 0, 0] = np.cos(x[:, None] - x[None])
    np.testing.assert_allclose(gram, gauges[anchor].T @ exact @ gauges[anchor], atol=2e-13, rtol=0)
    c = rng.normal(size=(len(x), k))
    c /= np.linalg.norm(c, axis=1)[:, None]
    np.testing.assert_allclose(
        fit.loss_rate(pred, dx, c @ gauges[anchor]), c[:, 0] ** 2, atol=2e-13, rtol=0
    )


@pytest.mark.parametrize(
    "coefficients",
    [
        np.zeros((2, 3)),
        np.zeros((2, 2, 3)),
        np.empty((0, 3, 2)),
        np.empty((2, 3, 0)),
        np.ones((2, 3, 2), complex),
        np.full((2, 3, 2), np.nan),
    ],
)
def test_invalid_frame_dimensions_or_dtype(coefficients):
    with pytest.raises(ValueError):
        FrameTransport(coefficients, 1.0, 1.0)


@pytest.mark.parametrize(
    "condition,minimum", [(0.99, 1), (np.inf, 1), (1, np.nan), (1, 0.84), (1, 1.01)]
)
def test_invalid_fit_diagnostics(condition, minimum):
    with pytest.raises(ValueError):
        FrameTransport(np.eye(2)[None], condition, minimum)


def test_invalid_queries_and_degenerate_prediction():
    model = two_rotors(np.eye(2))
    x = chart(np.array([0.1, 0.2]))
    c = np.eye(2)
    for bad in (x[0], x[:0], x[:, :2], x * np.nan, x.astype(complex)):
        with pytest.raises(ValueError):
            model.frames(bad)
    for dx, states in (
        (x[:1], c),
        (x, c[:, :1]),
        (x, 0.9 * c),
        (x, np.full_like(c, np.inf)),
        (1j * x, c),
    ):
        with pytest.raises(ValueError):
            model.loss_rate(x, dx, states)
    with pytest.raises(ValueError, match="conditioned"):
        model.loss_rate(np.zeros_like(x), x, c)


def test_invalid_training_features_and_misaligned_observations():
    x = np.column_stack((np.ones(5), np.arange(5)))
    ids = [2, 0]
    columns = np.tile(np.eye(2), (5, 2, 1, 1))
    for bad in (x[0], x[:0], x[:, :0], np.ones_like(x), x * np.nan):
        with pytest.raises(ValueError):
            fit_frame_transport(bad, columns, ids, 0)
    for bad in (columns[0], columns[:, :1], columns[:, :, :, :1], columns[:, :, :0, :0]):
        with pytest.raises(ValueError):
            fit_frame_transport(x, bad, ids, 0)
    with pytest.raises(ValueError, match="anchor"):
        fit_frame_transport(x, columns, ids, 1)
    with pytest.raises(ValueError, match="duplicate"):
        fit_frame_transport(x, columns, [0, 0], 0)


def test_reject_excessive_projection_hidden_by_regularization():
    # Individually contracting columns, nearly parallel landmarks. The
    # unshifted projection of row 2 has squared norm 1.237 > 1.
    w = 1 - 3e-10
    columns = np.array([[1, w], [w, 1], [0.9 + 8e-6, 0.9 - 8e-6]])[:, :, None, None]
    with pytest.raises(ValueError, match="negative projection residual"):
        fit_frame_transport(np.eye(3), columns, [0, 1], 0)


def test_source_block_averages_are_invariant_under_local_rotations():
    model = two_rotors(np.array([[1.6, 0.2], [0.2, 1.8]]))
    q = np.linspace(-0.5, 0.8, 7)
    x, dx = chart(q), tangent(q)
    a, b = np.cos(4 * q), np.sin(4 * q)
    states = np.array([[a, b], [b, -a]]).transpose(2, 0, 1)
    rate = model.subspace_loss_rate(x, dx, states)
    np.testing.assert_allclose(rate, 2.5, atol=1e-13, rtol=0)
    np.testing.assert_allclose(
        rate,
        np.mean([model.loss_rate(x, dx, c) for c in states.transpose(2, 0, 1)], axis=0),
        atol=1e-13,
        rtol=0,
    )
    for bad in [
        states[..., :0],
        states[..., 0],
        np.repeat(states, 2, axis=2),
        np.repeat(states[..., :1], 2, axis=2),
        states[:1],
    ]:
        with pytest.raises(ValueError):
            model.subspace_loss_rate(x, dx, bad)
    with pytest.raises(ValueError):
        model.loss_rate(x, dx, states)
