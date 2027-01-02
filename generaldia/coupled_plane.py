"""Locally transported multistate sine-DVR on a two-dimensional rectangle."""

from __future__ import annotations

import numpy as np

from .beh2_dynamics import AUTIME, BOHR, masses


def trans(a):
    return a.swapaxes(-2, -1)


def mv(a, b):
    return np.einsum("...ij,...j->...i", a, b)


def line_geometry(overlap, axis, spacing, mass):
    """Return local-to-line rotations and the positive external-state metric energy."""
    s = overlap.swapaxes(0, axis)
    left, d, r = np.linalg.svd(s, full_matrices=False)
    if d.max() > 1 + 1.0e-8 or d.min() < 1.0e-6:
        raise ValueError("Need contractive full-rank links")
    # Local coefficients are mapped to the first point of each line.
    rotation = left @ r
    eye = np.eye(s.shape[-1])
    q = np.empty((len(s) + 1, *s.shape[1:]))
    q[0] = eye
    for i in range(len(s)):
        q[i + 1] = q[i] @ rotation[i]
    metric = (2 * eye - trans(s[:-1]) @ s[:-1] - s[1:] @ trans(s[1:])) / (
        4 * mass * (spacing / BOHR) ** 2
    )
    return q[1:-1, 1:-1].swapaxes(0, axis).copy(), metric[:, 1:-1].swapaxes(0, axis).copy()


def _real(values):
    a = np.asarray(values)
    if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("Expected finite real arrays")
    return a.astype(np.float64, copy=False)


def _transform(a, axis):
    from scipy.fft import dst

    return dst(a, type=1, axis=axis, norm="ortho", workers=1)


class CoupledPlane:
    """Real electronic frames on a grid that includes the four Dirichlet walls.

    Hamiltonians are local matrices in hartree. The physical overlap from
    node i to node j is <Phi_i | Phi_j>, with i the bra. Supply nearest
    forward links on every line. Nuclear amplitudes use interior nodes with
    square-root quadrature weighting and the electronic index last.
    """

    def __init__(self, u, v, h, su, sv, *, metric=True):
        u, v, h, su, sv = map(_real, (u, v, h, su, sv))
        for q in (u, v):
            if (
                q.ndim != 1
                or len(q) < 4
                or q[1] <= q[0]
                or not np.allclose(np.diff(q), q[1] - q[0], rtol=1e-10, atol=1e-14)
            ):
                raise ValueError("Expected a uniform increasing axis in angstrom")
        n, m = len(u), len(v)
        if h.ndim != 4 or h.shape[-1] < 1:
            raise ValueError("Expected a matrix field")
        k = h.shape[-1]
        if h.shape != (n, m, k, k) or su.shape != (n - 1, m, k, k) or sv.shape != (n, m - 1, k, k):
            raise ValueError("Check Hamiltonian and link dimensions")
        if not np.allclose(h, trans(h), atol=1e-11, rtol=0):
            raise ValueError("Expected a symmetric potential")
        self.u, self.v = u[1:-1], v[1:-1]
        self.shape = (n - 2, m - 2, k)
        mu, mv_ = masses()
        self.qu, gu = line_geometry(su, 0, u[1] - u[0], mu)
        self.qv, gv = line_geometry(sv, 1, v[1] - v[0], mv_)
        self.g = gu + gv
        self.h = h[1:-1, 1:-1] + (self.g if metric else 0.0)
        self.w, self.vec = np.linalg.eigh(self.h)
        self.uv = self.qv @ trans(self.qu)
        self.tu = (np.arange(1, n - 1) * np.pi * BOHR / (u[-1] - u[0]))[:, None, None] ** 2 / (
            2 * mu
        )
        self.tv = (np.arange(1, m - 1) * np.pi * BOHR / (v[-1] - v[0]))[None, :, None] ** 2 / (
            2 * mv_
        )

    def check(self, z):
        z = np.asarray(z)
        if z.shape != self.shape or z.dtype.kind not in "iufc" or not np.isfinite(z).all():
            raise ValueError("Expected finite amplitudes on the open grid")
        return z

    def energy(self, z):
        z = self.check(z)
        return float(
            np.vdot(z, mv(self.h, z)).real
            + np.sum(self.tu * abs(_transform(mv(self.qu, z), 0)) ** 2)
            + np.sum(self.tv * abs(_transform(mv(self.qv, z), 1)) ** 2)
        )

    def stepper(self, dt_fs, order=4):
        """Build a symmetric second- or fourth-order step in atomic time units."""
        if (
            not isinstance(dt_fs, (float, int))
            or not np.isfinite(dt_fs)
            or not dt_fs
            or order not in (2, 4)
        ):
            raise ValueError("Invalid step or splitting order")
        dt = dt_fs / AUTIME
        c = 1 / (2 - 2 ** (1 / 3))
        durations = [dt] if order == 2 else [c * dt, (1 - 2 * c) * dt, c * dt]

        def kick(t):
            return (self.vec * np.exp(-1j * t * self.w)[..., None, :]) @ trans(self.vec)

        start = self.qu @ kick(durations[0] / 2)
        end = trans(start)
        middle = self.qu @ kick(sum(durations[:2]) / 2) @ trans(self.qu) if order == 4 else None
        factors = [(np.exp(-0.5j * t * self.tu), np.exp(-1j * t * self.tv)) for t in durations]

        def step(z):
            z = mv(start, self.check(z))
            for j, (ku, kv) in enumerate(factors):
                if j:
                    z = mv(middle, z)
                z = _transform(_transform(z, 0) * ku, 0)
                z = mv(self.uv, z)
                z = _transform(_transform(z, 1) * kv, 1)
                z = mv(trans(self.uv), z)
                z = _transform(_transform(z, 0) * ku, 0)
            return mv(end, z)

        return step
