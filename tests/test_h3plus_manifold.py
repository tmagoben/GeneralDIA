"""Analytic anchor transport, gauge covariance and held-out polynomial recovery."""

import runpy
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from generaldia.h3plus_manifold import anchor_operators, fit_manifold

ALIGNED = runpy.run_path(str(Path(__file__).parents[1] / "examples/20_h3plus_mixing.py"))[
    "aligned_triangle"
]


def synthetic_frames(m=6):
    q = np.eye(m)
    q[:3, :3] = [[0.8, -0.6, 0], [0.6, 0.8, 0], [0, 0, -1]]
    # Anisotropic contraction with smallest principal value 0.88.
    c = np.eye(m) * 0.93
    c[1:3, 1:3] = [[0.92, 0.04], [0.04, 0.92]]
    s = np.stack([q, q @ c])
    e = np.tile(np.arange(m, dtype=float), (2, 1))
    e[:, :3] = [-1.5, -0.5, -0.5]
    d = np.zeros((2, 3, m, m))
    d[:, 0, 0, 2] = d[:, 0, 2, 0] = 2
    d[:, 1, 1, 1] = 1
    d[:, 2, 1, -1] = d[:, 2, -1, 1] = 0.4
    return s, e, d


@pytest.mark.parametrize("k", [3, 6])
def test_polar_transport_keeps_reflections_and_removes_contraction(k):
    s, e, d = synthetic_frames()
    if k == 3:
        s[1, 0, 4] = 0.02  # Discarded columns must be removed before the polar factor.
    ops, floor = anchor_operators(s, e, d, k)
    assert ops.shape == (2, 4, k, k)
    assert floor == pytest.approx(0.88)
    np.testing.assert_allclose(ops[0], ops[1], atol=1e-12, rtol=0)
    h = [[-1.14, -0.48, 0], [-0.48, -0.86, 0], [0, 0, -0.5]]
    mu = [[0, 0, -1.6], [0, 0, -1.2], [-1.6, -1.2, 0]]
    np.testing.assert_allclose(ops[0, :2, :3, :3], [h, mu], atol=1e-12, rtol=0)
    np.testing.assert_allclose(np.linalg.eigvalsh(ops[:, 0]), e[:, :k], atol=1e-12, rtol=0)


@pytest.mark.parametrize("k", [3, 6])
def test_target_signs_and_doublet_rotations_cancel_while_anchor_rotations_conjugate(k):
    s, e, d = synthetic_frames()
    ops, _ = anchor_operators(s, e, d, k)
    rng = np.random.default_rng(173)
    target = np.stack([np.diag([-1.0, 1, 1, -1, 1, -1]), np.eye(6)])
    target[1, 1:3, 1:3] = [[0.6, -0.8], [0.8, 0.6]]
    changed = target[:, None].swapaxes(-2, -1) @ d @ target[:, None]
    rotated, _ = anchor_operators(s @ target, e, changed, k)
    np.testing.assert_allclose(rotated, ops, atol=1e-12, rtol=0)
    anchor = np.eye(6)
    anchor[:k, :k] = np.linalg.qr(rng.normal(size=(k, k)))[0]
    anchored, _ = anchor_operators(anchor.T @ s, e, d, k)
    a = anchor[:k, :k]
    np.testing.assert_allclose(anchored, a.T @ ops @ a, atol=1e-12, rtol=0)


@pytest.mark.parametrize(("k", "boundary"), [(3, 3), (6, 3), (6, 6)])
def test_unresolved_pair_or_retained_boundary_rejected(k, boundary):
    s, e, d = synthetic_frames(21)
    anchor_operators(s, e, d, k)
    e[1, boundary] = e[1, boundary - 1] + 0.0009
    with pytest.raises(ValueError):
        anchor_operators(s, e, d, k)


def test_invalid_anchor_data_rejected():
    s, e, d = synthetic_frames()
    weak = s.copy()
    weak[1] *= 0.96
    skew = d.copy()
    skew[0, 1, 0, 2] += 1
    for args in [
        (weak, e, d, 3),
        (s * 1.01, e, d, 6),
        (s, e[:, ::-1], d, 6),
        (s[:1], e, d, 3),
        (s, e, skew, 3),
        (s, e, np.full_like(d, np.nan), 6),
        (s.astype(complex), e, d, 6),
        (s, e, d, 4),
    ]:
        with pytest.raises(ValueError):
            anchor_operators(*args)


def polynomial_grid(points, k=3):
    # Generate independent symmetric matrix polynomials via NumPy's power series.
    coeff = np.random.default_rng(14).normal(size=(3, 4, 4, 4, k, k))
    for j, degree in product(range(4), repeat=2):
        if j + degree > 3:
            coeff[:, j, degree] = 0
    t, x, y = np.array(points).T
    values = np.polynomial.polynomial.polyval3d((t - 0.875) / 0.05, x / 0.06, y / 0.06, coeff)
    ops = np.moveaxis(values, -1, 0)
    return np.stack([ALIGNED(*p) for p in points]), ops + ops.swapaxes(-2, -1)


MODES = (-0.05, -0.015, 0.02, 0.055)
GRID = list(product((0.85, 0.875, 0.90), MODES, MODES))


@pytest.mark.parametrize("k", [3, 6])
def test_all_30_terms_generalize_to_unseen_shapes_and_lengths(k):
    fitted = fit_manifold(*polynomial_grid(GRID, k))
    xyz, expected = polynomial_grid([(0.86, 0.02, -0.03), (0.89, -0.04, 0.033)], k)
    np.testing.assert_allclose(fitted.predict(xyz), expected, atol=1e-11, rtol=0)


def test_fit_rejects_rank_deficiency_nonfinite_data_and_nonsymmetric_targets():
    xyz, ops = polynomial_grid(GRID)
    skew = ops.copy()
    skew[1, 3, 2, 1] += 0.01
    for x, y in [
        (xyz[:32], ops[:32]),  # Enough rows, but only two distinct mean bonds.
        (np.full_like(xyz, np.inf), ops),
        (xyz, np.full_like(ops, np.nan)),
        (xyz, skew),
        (xyz, ops.astype(complex)),
        (xyz, ops[:-1]),
    ]:
        with pytest.raises(ValueError):
            fit_manifold(x, y)


def test_missing_states_and_malformed_geometry_rejected():
    s, e, d = synthetic_frames()
    for spectra in (e[:, :2], e[:0], e[0]):
        with pytest.raises(ValueError, match="spectra"):
            anchor_operators(s, spectra, d, 3)
    e[0, 1] = e[0, 0]
    with pytest.raises(ValueError, match="boundary 1"):
        anchor_operators(s, e, d, 3)
    xyz, labels = polynomial_grid(GRID)
    fit = fit_manifold(xyz, labels)
    for invalid in (xyz[:0], xyz[0], xyz[:, :2], xyz[:, [0, 0, 2]]):
        with pytest.raises(ValueError):
            fit.predict(invalid)
