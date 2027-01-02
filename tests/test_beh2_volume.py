"""Asymmetric BeH2 coordinates, separability and independent matrix evolution."""

import numpy as np
import pytest

from generaldia import SinePlane, SineVolume
from generaldia.beh2_dynamics import AUTIME, BOHR, MBE, MH, masses
from generaldia.beh2_volume import bond_lengths


def test_cartesian_masses_and_bond_exchange():
    weights = np.array([MBE, MH, MH])
    # Unshifted x,z positions have Be at zero. Remove translation from the three tangents.
    basis = np.array(
        [[[0, 0], [0, -1], [0, 1]], [[0, 0], [1, 0], [1, 0]], [[0, 0], [0, 1], [0, 1]]], float
    )
    basis -= np.average(basis, axis=1, weights=weights)[:, None]
    mu, mv = masses()
    np.testing.assert_allclose(
        np.einsum("aij,i,bij->ab", basis, weights, basis), np.diag([mu, mv, mv]), atol=1e-11
    )
    q = np.array([1.34, -0.08, 0.13])
    xyz = np.einsum("aij,a->ij", basis, q)
    r = bond_lengths(*q)
    np.testing.assert_allclose(np.linalg.norm(xyz[[2, 1]] - xyz[0], axis=-1), r)
    np.testing.assert_allclose(bond_lengths(*(-q * np.array([-1, 1, 1]))), r[::-1])


def matrices(nodes, mass):
    j = np.arange(1, len(nodes) + 1)
    basis = np.sqrt(2 / (len(j) + 1)) * np.sin(np.outer(j, j) * np.pi / (len(j) + 1))
    length = (nodes[1] - nodes[0]) * (len(j) + 1) / BOHR
    return (basis * ((np.pi * j / length) ** 2 / (2 * mass))) @ basis.T


def test_volume_dense_dynamics_and_axial_purity():
    u = np.linspace(1.25, 1.45, 5)
    v = np.linspace(-0.11, 0.11, 4)
    a = np.linspace(-0.14, 0.14, 6)
    field = 0.5 * (u[:, None, None] - 1.35 + v[None, :, None] * a[None, None, :]) ** 2
    p = SineVolume(u, v, a, field)
    mu, mv = masses()
    h = np.diag(field.ravel())
    for i, (x, m) in enumerate(zip([u, v, a], [mu, mv, mv], strict=True)):
        h += np.kron(
            np.eye(int(np.prod(field.shape[:i]))),
            np.kron(matrices(x, m), np.eye(int(np.prod(field.shape[i + 1 :])))),
        )
    r = p.gaussian([1.36, 0.025, 0.05], [0.046, 0.07, 0.055])
    assert p.axial_purity(r) == pytest.approx(1, abs=1e-14)
    assert p.energy(r) == pytest.approx(np.vdot(r.ravel(), h @ r.ravel()).real, abs=1e-13)
    e, b = np.linalg.eigh(h)
    expected = b @ (np.exp(-0.16j * e / AUTIME) * (b.T @ r.ravel()))
    q = r.copy()
    for _ in range(8):
        q = p.stepper(0.02)(q)
    np.testing.assert_allclose(q.ravel(), expected, atol=2e-10, rtol=0)
    assert p.axial_purity(q) == pytest.approx(
        np.sum(np.linalg.svd(q.reshape(-1, len(a)), compute_uv=False) ** 4), abs=1e-13
    )
    for _ in range(8):
        q = p.stepper(-0.02)(q)
    np.testing.assert_allclose(q, r, atol=1e-13, rtol=0)


def test_product_factorization():
    u, v, a = np.linspace(1.12, 1.52, 20), np.linspace(-0.3, 0.3, 19), np.linspace(-0.25, 0.25, 15)
    xy = (u[:, None] - 1.32 + 0.5 * v[None, :] ** 2) ** 2
    plane = SinePlane(u, v, xy)
    vol = SineVolume(u, v, a, xy[..., None] + a[None, None, :] ** 2)
    z = vol.gaussian([1.34, 0.055, 0.08], [0.05, 0.06, 0.045])
    x = z.sum(axis=-1)
    x = x / np.linalg.norm(x)
    for _ in range(10):
        z = vol.stepper(0.1)(z)
        x = plane.stepper(0.1)(x)
    np.testing.assert_allclose((abs(z) ** 2).sum(axis=-1), abs(x) ** 2, rtol=0, atol=1e-14)
    assert vol.axial_purity(z) == pytest.approx(1, abs=1e-12)


def test_volume_bad_inputs():
    u = np.array([1.0, 1.15, 1.3])
    a = np.array([-0.1, 0.0, 0.1])
    f = np.zeros((3, 3, 3))
    for x, y in [(a, f), (u, f * 1j), (u, f[..., 0]), (u, f * np.nan)]:
        with pytest.raises(ValueError):
            SineVolume(x, a, a, y)
    p = SineVolume(u, a, a, f)
    for c, w in [
        ([1, 0], [1] * 3),
        ([1, 0, 0], [0.01, 0, 0.05]),
        ([1, 0, 0], [0.01, np.inf, 1]),
        ([1.05, 0, 0], [1e-10] * 3),
    ]:
        with pytest.raises(ValueError):
            p.gaussian(c, w)
    with pytest.raises(ValueError):
        p.axial_purity(f[:, 0])
