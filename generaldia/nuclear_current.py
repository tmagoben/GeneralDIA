"""Gauge-covariant probability currents and directional flux for a CoupledPlane."""

from __future__ import annotations

import numpy as np

from .beh2_dynamics import AUTIME, BOHR, masses


def _sine_derivative(z, spacing):
    """Derivative of the type-I sine interpolant along its first axis."""
    from scipy.fft import dct, dst

    n = z.shape[0] + 1
    k = np.arange(1, n).reshape((n - 1,) + (1,) * (z.ndim - 1)) * np.pi / (spacing * n)
    spec = dst(z, type=1, axis=0, norm="ortho", workers=1)
    extended = np.zeros((n + 1, *z.shape[1:]), dtype=spec.dtype)
    extended[1:-1] = spec * k
    return dct(extended, type=1, axis=0, workers=1)[1:-1] / np.sqrt(2 * n)


def probability_current(plane, state):
    """Return total current density in 1/(angstrom fs), with mass order (u,v)."""
    z = plane.check(state)
    area = (plane.u[1] - plane.u[0]) * (plane.v[1] - plane.v[0])
    currents = []
    for axis, (x, q, mass) in enumerate(
        zip((plane.u, plane.v), (plane.qu, plane.qv), masses(), strict=True)
    ):
        y = np.einsum("...ij,...j->...i", q, z).swapaxes(axis, 0)
        grad = _sine_derivative(y, x[1] - x[0])
        j = np.einsum("...k,...k->...", y.conj(), grad).imag
        currents.append(j.swapaxes(axis, 0) * (BOHR**2 / (mass * AUTIME * area)))
    return tuple(currents)


def cut_flux(plane, state, cut, axis=0):
    """Exact instantaneous rate of mass to the right of a cut in the discrete model.

    A positive value moves probability into q > cut. Result has units of 1/fs.
    The definition uses the kinetic commutator, so spectrally nonlocal
    transport across the cut is included.
    """
    from scipy.fft import dst

    if (
        not isinstance(axis, (int, np.integer))
        or axis not in (0, 1)
        or not isinstance(cut, (int, float, np.integer, np.floating))
        or not np.isfinite(cut)
    ):
        raise ValueError("Invalid cut")
    z = plane.check(state)
    x, q, t = (plane.u, plane.qu, plane.tu) if axis == 0 else (plane.v, plane.qv, plane.tv)
    if not x[0] <= cut < x[-1]:
        raise ValueError("Cut must separate interior nodes")
    y = np.einsum("...ij,...j->...i", q, z)
    coeff = dst(y, type=1, axis=axis, norm="ortho", workers=1)
    kinetic = dst(t * coeff, type=1, axis=axis, norm="ortho", workers=1)
    rate = np.einsum("...k,...k->...", y.conj(), kinetic).imag
    return float((2 / AUTIME) * rate.swapaxes(0, axis)[x > cut].sum())
