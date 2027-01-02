"""Nuclear probability current against analytic modes and discrete continuity."""

import numpy as np
import pytest

from generaldia import CoupledPlane, cut_flux, probability_current
from generaldia.beh2_dynamics import AUTIME, BOHR, masses


def plane(seed=21):
    rng = np.random.default_rng(seed)
    u, v = np.linspace(1, 2, 12), np.linspace(-0.2, 0.4, 9)
    h = rng.normal(size=(12, 9, 2, 2)) * 0.01
    h += h.swapaxes(-2, -1).copy()
    f = np.linalg.qr(np.eye(5, 2) + rng.normal(size=(12, 9, 5, 2)) * 0.14)[0]
    su = f[:-1].swapaxes(-2, -1) @ f[1:]
    sv = f[:, :-1].swapaxes(-2, -1) @ f[:, 1:]
    p = CoupledPlane(u, v, h, su, sv)
    z = rng.normal(size=p.shape) + 1j * rng.normal(size=p.shape)
    z /= np.linalg.norm(z)
    o = np.linalg.qr(rng.normal(size=h.shape))[0]
    o[::2, ::3, :, 0] *= -1
    t = o.swapaxes(-1, -2)
    other = CoupledPlane(u, v, t @ h @ o, t[:-1] @ su @ o[1:], t[:, :-1] @ sv @ o[:, 1:])
    return p, z, other, (t[1:-1, 1:-1] @ z[..., None])[..., 0]


def test_physical_units_and_sine_modes():
    u, v = np.linspace(1, 1.8, 14), np.linspace(-0.2, 0.3, 9)
    h = np.zeros((len(u), len(v), 1, 1))
    p = CoupledPlane(u, v, h, np.ones_like(h[:-1]), np.ones_like(h[:, :-1]))
    ku, kv = np.pi / np.ptp(u), np.pi / np.ptp(v)
    a, b = ku * (p.u[:, None] - u[0]), kv * (p.v[None, :] - v[0])
    x, y = np.sin(3 * a) + 1j * np.sin(5 * a), np.sin(2 * b) - 1j * np.sin(7 * b)
    dx = ku * (3 * np.cos(3 * a) + 5j * np.cos(5 * a))
    dy = kv * (2 * np.cos(2 * b) - 7j * np.cos(7 * b))
    z = x * y
    area = (u[1] - u[0]) * (v[1] - v[0])
    ju, jv = probability_current(p, z[..., None] * np.sqrt(area))
    for j, grad, m in zip((ju, jv), (dx * y, x * dy), masses(), strict=True):
        exact = (z.conj() * grad).imag * BOHR**2 / (m * AUTIME)
        np.testing.assert_allclose(j, exact, atol=1e-14, rtol=1e-12)


@pytest.mark.parametrize("axis,cut", [(0, 1.51), (1, 0.071)])
def test_continuity_in_both_directions(axis, cut):
    p, z, q, w = plane()
    grid = (p.u, p.v)[axis]

    def mass(t):
        a = p.stepper(t)(z).swapaxes(0, axis)
        return np.sum(abs(a[grid > cut]) ** 2)

    dt = 1e-5
    rate = cut_flux(p, z, cut, axis)
    assert rate == pytest.approx((mass(dt) - mass(-dt)) / (2 * dt), abs=2e-9, rel=0)
    assert rate == pytest.approx(cut_flux(q, w, cut, axis), abs=1e-13, rel=0)
    assert rate == pytest.approx(-cut_flux(p, z.conj(), cut, axis), abs=1e-13, rel=0)
    assert cut_flux(p, z.real, cut, axis) == 0


def test_local_rotations_and_time_reversal():
    p, z, q, w = plane()
    j = np.stack(probability_current(p, z))
    assert np.max(abs(j)) > 0.001
    np.testing.assert_allclose(j, probability_current(q, w), atol=1e-13, rtol=0)
    np.testing.assert_allclose(-j, probability_current(p, z.conj()), atol=1e-13, rtol=0)
    np.testing.assert_array_equal(np.stack(probability_current(p, z.real)), 0.0)


def test_reject_ambiguous_cuts_and_bad_states():
    p, z, _, _ = plane()
    for axis, cut in [(2, 1.5), (0, 1.0), (1, p.v[-1]), (1, np.nan), (1, 1j), (1, "a"), (0.0, 1.5)]:
        with pytest.raises(ValueError):
            cut_flux(p, z, cut, axis)
    for bad in [z[..., 0], z * np.nan]:
        with pytest.raises(ValueError):
            probability_current(p, bad)
        with pytest.raises(ValueError):
            cut_flux(p, bad, 1.5)
