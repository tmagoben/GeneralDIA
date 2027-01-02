"""Dense, frame-covariance, and dimension-reduction checks for the 3D propagator."""

import numpy as np
import pytest

from generaldia.beh2_dynamics import AUTIME, BOHR, masses
from generaldia.beh2_volume import SineVolume
from generaldia.coupled_plane import CoupledPlane
from generaldia.coupled_volume import CoupledVolume


def overlaps(frames):
    links = []
    for axis in range(3):
        p = frames.swapaxes(0, axis)
        links.append((p[:-1].swapaxes(-1, -2) @ p[1:]).swapaxes(0, axis))
    return links


def sample():
    rng = np.random.default_rng(25)
    axes = (np.linspace(1.25, 1.68, 6), np.linspace(-0.20, 0.20, 5), np.linspace(-0.12, 0.12, 4))
    shape = tuple(map(len, axes))
    # Truncate a five-dimensional ambient space to two local states. The
    # orthogonal polar transport around a plaquette need not close.
    f = np.linalg.qr(np.eye(5, 2) + 0.21 * rng.normal(size=(*shape, 5, 2)))[0]
    w = rng.normal(size=(*shape, 2, 2)) * 0.018
    h = w + w.swapaxes(-1, -2)
    z = rng.normal(size=(4, 3, 2, 2)) + 1j * rng.normal(size=(4, 3, 2, 2))
    return axes, f, h, z / np.linalg.norm(z)


def direct(axes, f, h, metric):
    """Build H using direct paths and projection into the discarded space."""
    shape = tuple(len(q) - 2 for q in axes)
    out = np.zeros((*shape, 2, *shape, 2))
    mu, mv = masses()
    for p in np.ndindex(shape):
        out[(*p, slice(None), *p)] = h[tuple(j + 1 for j in p)]
    for d, (q, m) in enumerate(zip(axes, (mu, mv, mv), strict=True)):
        n = len(q) - 2
        j = np.arange(1, n + 1)
        basis = np.sqrt(2 / (n + 1)) * np.sin(np.pi * np.outer(j, j) / (n + 1))
        energies = (j * np.pi * BOHR / (q[-1] - q[0])) ** 2 / (2 * m)
        kinetic = (basis * energies) @ basis.T
        for p in np.ndindex(shape):

            def site(i, point=p, axis=d):
                return (*point[:axis], i, *point[axis + 1 :])

            def frame(i, loc=site):
                return f[tuple(k + 1 for k in loc(i))]

            i = p[d]
            row = (*p, slice(None))
            if metric:
                center = frame(i)
                for neighbor in (frame(i - 1), frame(i + 1)):
                    lost = center - neighbor @ (neighbor.T @ center)
                    out[(*row, *p)] += lost.T @ lost * (BOHR / (q[1] - q[0])) ** 2 / (4 * m)
            for target in range(n):
                rot = np.eye(2)
                step = 1 if target >= i else -1
                for k in range(i, target, step):
                    link = frame(k).T @ frame(k + step)
                    vals, vec = np.linalg.eigh(link.T @ link)
                    rot = rot @ link @ ((vec / np.sqrt(vals)) @ vec.T)
                out[(*row, *site(target))] += rot * kinetic[i, target]
    return out.reshape(2 * np.prod(shape), -1)


@pytest.mark.parametrize("metric", [False, True])
def test_volume_against_independent_dense_hamiltonian(metric):
    axes, f, h, z = sample()
    model = CoupledVolume(*axes, h, *overlaps(f), metric=metric)
    H = direct(axes, f, h, metric)
    np.testing.assert_allclose(H, H.T, atol=2e-15, rtol=0)
    np.testing.assert_allclose(
        model.energy(z), np.vdot(z.ravel(), H @ z.ravel()), atol=2e-14, rtol=0
    )
    assert np.min(np.linalg.eigvalsh(model.g)) > 0
    e, V = np.linalg.eigh(H)
    exact = V @ (np.exp(-1j * e * 0.12 / AUTIME) * (V.T @ z.ravel()))
    z0 = z.copy()
    for order in (2, 4):
        errors = []
        for count in (4, 8):
            dt = 0.12 / count
            step, reverse = model.stepper(dt, order), model.stepper(-dt, order)
            y = z
            for _ in range(count):
                y = step(y)
            assert abs(np.linalg.norm(y) - 1) < 1e-12
            errors.append(np.linalg.norm(y.ravel() - exact))
            for _ in range(count):
                y = reverse(y)
            np.testing.assert_allclose(y, z0, rtol=0, atol=5e-13)
        assert errors[0] / errors[1] == pytest.approx(2**order, rel=0.025)
    np.testing.assert_array_equal(z, z0)


def test_local_basis_changes_on_all_lines():
    axes, f, h, z = sample()
    p = CoupledVolume(*axes, h, *overlaps(f))
    o = np.linalg.qr(np.random.default_rng(211).normal(size=h.shape))[0]
    o[::2, 1::2, ::2, :, 0] *= -1
    t = o.swapaxes(-1, -2)
    q = CoupledVolume(*axes, t @ h @ o, *overlaps(f @ o))
    local = t[1:-1, 1:-1, 1:-1]

    def rotate(z):
        return (local @ z[..., None])[..., 0]

    np.testing.assert_allclose(q.g, local @ p.g @ local.swapaxes(-1, -2), rtol=0, atol=2e-14)
    assert q.energy(rotate(z)) == pytest.approx(p.energy(z), abs=1e-14)
    for order in (2, 4):
        np.testing.assert_allclose(
            q.stepper(0.06, order)(rotate(z)), rotate(p.stepper(0.06, order)(z)), atol=5e-14, rtol=0
        )


def test_identity_links_reproduce_scalar_volume():
    axes, _, h, z = sample()
    v = h[..., :1, :1]
    eye = np.ones_like(v)
    p = CoupledVolume(*axes, v, eye[:-1], eye[:, :-1], eye[:, :, :-1])
    s = SineVolume(p.u, p.v, p.a, v[1:-1, 1:-1, 1:-1, 0, 0])
    np.testing.assert_allclose(
        p.stepper(0.05)(z[..., :1])[..., 0], s.stepper(0.05)(z[..., 0]), atol=5e-14, rtol=0
    )


def test_reduces_to_transported_plane_times_free_axial_mode():
    axes, f, h, z = sample()
    f = np.broadcast_to(f[:, :, :1], f.shape)
    h = np.broadcast_to(h[:, :, :1], h.shape)
    su, sv, sa = overlaps(f)
    p = CoupledVolume(*axes, h, su, sv, sa)
    q = CoupledPlane(*axes[:2], h[:, :, 0], su[:, :, 0], sv[:, :, 0])
    axial = np.sin(np.pi * np.arange(1, len(axes[2]) - 1) / (len(axes[2]) - 1))
    e = (np.pi * BOHR / np.ptp(axes[2])) ** 2 / (2 * masses()[1])

    def lift(x):
        return x[:, :, None, :] * axial[None, None, :, None]

    x = z[:, :, 0]
    for order in (2, 4):
        y = p.stepper(0.07, order)(lift(x))
        target = lift(q.stepper(0.07, order)(x)) * np.exp(-1j * e * 0.07 / AUTIME)
        np.testing.assert_allclose(y, target, atol=5e-14, rtol=0)


def test_invalid_grids_frames_states_and_steps():
    axes, f, h, z = sample()
    su, sv, sa = overlaps(f)
    args = [*axes, h, su, sv, sa]
    for index, replacement in [
        (0, -axes[0][::-1]),
        (1, axes[1] ** 2),
        (2, axes[2][:-1]),
        (3, h[..., 0]),
        (3, h + np.array([[0, 1], [0, 0]])),
        (3, h[..., 0:0, 0:0]),
        (4, su * 1j),
        (5, sv[..., 0]),
        (6, sa * 2),
        (6, sa * 0),
        (5, sv * np.nan),
    ]:
        modified = args.copy()
        modified[index] = replacement
        with pytest.raises(ValueError):
            CoupledVolume(*modified)
    with pytest.raises(ValueError):
        CoupledVolume(*args, metric="off")
    p = CoupledVolume(*args)
    for dt, order in [(0.0, 2), (0.01, 3), (np.inf, 4), (1j, 2), (0.1, 4.0), (True, 2)]:
        with pytest.raises(ValueError):
            p.stepper(dt, order)
    for bad in (z[..., 0], z * np.nan):
        with pytest.raises(ValueError):
            p.energy(bad)
        with pytest.raises(ValueError):
            p.stepper(0.01)(bad)
