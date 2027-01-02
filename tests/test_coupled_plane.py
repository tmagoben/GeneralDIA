"""Direct matrix, gauge and reduction tests of multistate nuclear dynamics."""

import numpy as np
import pytest

from generaldia import CoupledPlane, SinePlane
from generaldia.beh2_dynamics import AUTIME, BOHR, masses


def sample():
    # Electronic frames lie in R^4. The two projected generators along
    # different axes need not commute around a plaquette.
    rng = np.random.default_rng(20)
    u = np.linspace(1.3, 1.8, 7)
    v = np.linspace(-0.2, 0.2, 6)
    h = rng.normal(size=(len(u), len(v), 2, 2)) * 0.02
    h = h + h.swapaxes(-1, -2)
    f = np.linalg.qr(np.eye(4, 2) + rng.normal(size=(len(u), len(v), 4, 2)) * 0.16)[0]
    su = f[:-1].swapaxes(-1, -2) @ f[1:]
    sv = f[:, :-1].swapaxes(-1, -2) @ f[:, 1:]
    z = rng.normal(size=(5, 4, 2)) + 1j * rng.normal(size=(5, 4, 2))
    return u, v, h, su, sv, z / np.linalg.norm(z)


def line_matrix(grid, mass):
    j = np.arange(1, len(grid) - 1)
    basis = np.sqrt(2 / (len(j) + 1)) * np.sin(np.pi * np.outer(j, j) / (len(j) + 1))
    return (basis * ((j * np.pi * BOHR / (grid[-1] - grid[0])) ** 2 / (2 * mass))) @ basis.T


def dense(u, v, h, su, sv):
    """Construct each nonlocal kinetic block by direct products of links."""
    mu, mv = masses()
    nx, ny = len(u) - 2, len(v) - 2
    a, b = line_matrix(u, mu), line_matrix(v, mv)
    H = np.zeros((nx, ny, 2, nx, ny, 2))
    for i, j in np.ndindex(nx, ny):
        site = h[i + 1, j + 1].copy()
        for links, mass, dx in [
            ((su[i, j + 1].T, su[i + 1, j + 1]), mu, u[1] - u[0]),
            ((sv[i + 1, j].T, sv[i + 1, j + 1]), mv, v[1] - v[0]),
        ]:
            for link in links:
                site += (np.eye(2) - link @ link.T) * BOHR**2 / (4 * mass * dx**2)
        H[i, j, :, i, j, :] = site
        for k in range(nx):
            p = np.eye(2)
            for link in su[min(i, k) + 1 : max(i, k) + 1, j + 1]:
                left, _, r = np.linalg.svd(link)
                p = p @ left @ r
            H[i, j, :, k, j, :] += a[i, k] * (p if k >= i else p.T)
        for k in range(ny):
            p = np.eye(2)
            for link in sv[i + 1, min(j, k) + 1 : max(j, k) + 1]:
                left, _, r = np.linalg.svd(link)
                p = p @ left @ r
            H[i, j, :, i, k, :] += b[j, k] * (p if k >= j else p.T)
    return H.reshape(2 * nx * ny, -1)


def test_coupled_evolution_against_direct_diagonalization():
    u, v, h, su, sv, z = sample()
    p = CoupledPlane(u, v, h, su, sv)
    H = dense(u, v, h, su, sv)
    np.testing.assert_allclose(H, H.T, atol=2e-15)
    assert p.energy(z) == pytest.approx(np.vdot(z.ravel(), H @ z.ravel()).real, abs=2e-14)
    e, q = np.linalg.eigh(H)
    exact = q @ (np.exp(-1j * e * 0.08 / AUTIME) * (q.T @ z.ravel()))
    for order in [2, 4]:
        errors = []
        for n in (4, 8):
            y = z.copy()
            step = p.stepper(0.08 / n, order)
            for _ in range(n):
                y = step(y)
            errors.append(np.linalg.norm(y.ravel() - exact))
            reverse = p.stepper(-0.08 / n, order)
            for _ in range(n):
                y = reverse(y)
            np.testing.assert_allclose(y, z, atol=1e-12, rtol=0)
        assert errors[0] / errors[1] == pytest.approx(2**order, rel=0.04)


def test_local_basis_changes_leave_the_physics_invariant():
    u, v, h, su, sv, z = sample()
    p = CoupledPlane(u, v, h, su, sv)
    o = np.linalg.qr(np.random.default_rng(33).normal(size=h.shape))[0]
    o[1::2, ::2, :, 0] *= -1
    t = o.swapaxes(-1, -2)
    q = CoupledPlane(u, v, t @ h @ o, t[:-1] @ su @ o[1:], t[:, :-1] @ sv @ o[:, 1:])

    def rotate(c):
        return (t[1:-1, 1:-1] @ c[..., None])[..., 0]

    assert q.energy(rotate(z)) == pytest.approx(p.energy(z), abs=1e-14)
    np.testing.assert_allclose(
        q.stepper(0.07)(rotate(z)), rotate(p.stepper(0.07)(z)), atol=1e-13, rtol=0
    )


def test_identity_links_reduce_to_scalar_propagation():
    u, v, h, su, sv, z = sample()
    p = CoupledPlane(
        u,
        v,
        h[..., :1, :1],
        np.ones_like(su[..., :1, :1]),
        np.ones_like(sv[..., :1, :1]),
        metric=False,
    )
    scalar = SinePlane(p.u, p.v, h[1:-1, 1:-1, 0, 0])
    np.testing.assert_allclose(
        p.stepper(0.04)(z[..., :1])[..., 0], scalar.stepper(0.04)(z[..., 0]), atol=1e-13, rtol=0
    )


def test_reject_invalid_frames_and_states():
    u, v, h, su, sv, z = sample()
    for args in [
        (v**2, v, h, su, sv),
        (u, v, h[..., :1], su, sv),
        (u, v, h[..., 0, 0], su, sv),
        (u, v, h, su * 1j, sv),
        (u, v, h, su, 2 * sv),
        (u, v, h, np.zeros_like(su), sv),
        (u, v, h + np.array([[0, 1], [0, 0]]), su, sv),
    ]:
        with pytest.raises(ValueError):
            CoupledPlane(*args)
    box = CoupledPlane(u, v, h, su, sv)
    for t, order in [(0, 4), (0.1, 3), (np.inf, 2)]:
        with pytest.raises(ValueError):
            box.stepper(t, order)
    with pytest.raises(ValueError):
        box.energy(z * np.nan)
