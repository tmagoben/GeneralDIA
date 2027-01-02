"""Two-dimensional equal-bond planar dynamics in mass-orthogonal coordinates.

u is half the H-H separation. v is the signed Be to H-pair midpoint
displacement perpendicular to that line. The center of mass is removed.
The H-H axis is fixed. The wavefunction array contains quadrature weights
via a square root, so its Euclidean squared norm is the probability.
"""

from __future__ import annotations

import numpy as np

BOHR = 0.529177210544  # angstrom
AUTIME = 0.024188843265864  # fs
EV = 27.21138624598
MH = 1836.152673426
MBE = 16424.2  # approximate 9-Be nuclear mass in electron masses


def masses(mh=MH, mbe=MBE):
    """Effective masses for u and v in electron masses."""
    if not (0.0 < mh < np.inf and 0.0 < mbe < np.inf):
        raise ValueError("Expected positive finite masses")
    return 2 * mh, 2 * mh * mbe / (2 * mh + mbe)


def coordinates(u, v):
    """Return equal bond length (angstrom) and signed bend (radians)."""
    return np.hypot(u, v), 2 * np.arctan2(v, u)


def inverse(R, b):
    """Transform equal-bond distances and signed bends in radians to u, v."""
    return R * np.cos(b / 2), R * np.sin(b / 2)


def _axis(raw):
    x = np.asarray(raw)
    if x.ndim != 1 or x.size < 2 or x.dtype.kind not in "iuf" or not np.isfinite(x).all():
        raise ValueError("Expected at least two finite real interior nodes")
    x = x.astype(float)
    dx = np.diff(x)
    if dx[0] <= 0 or not np.allclose(dx, dx[0], rtol=1e-10, atol=1e-14):
        raise ValueError("Expected increasing uniformly spaced nodes")
    return x


def _sine(a):
    from scipy.fft import dstn

    return dstn(a, type=1, norm="ortho", workers=1)


def _frequencies(x, mass):
    length = (x.size + 1) * (x[1] - x[0]) / BOHR
    return (np.pi * np.arange(1, x.size + 1) / length) ** 2 / (2 * mass)


class _SineBox:
    """Shared sine interpolation and unitary evolution for rectangular grids."""

    def _state(self, psi):
        a = np.asarray(psi)
        if a.shape != self.V.shape or a.dtype.kind not in "iufc" or not np.isfinite(a).all():
            raise ValueError("Expected a finite state on the full grid")
        return a

    def energy(self, psi):
        """Return the expectation of T + V for a normalized state, in hartree."""
        psi = self._state(psi)
        return float(np.sum(self.T * abs(_sine(psi)) ** 2) + np.sum(self.V * abs(psi) ** 2))

    def stepper(self, dt_fs):
        """Return a reversible fourth-order split step. Negative dt evolves backward."""
        if not np.isscalar(dt_fs) or not np.isreal(dt_fs) or not np.isfinite(dt_fs) or dt_fs == 0:
            raise ValueError("Expected a finite nonzero time step in fs")
        w = 1 / (2 - 2 ** (1 / 3))
        # Compose three Strang steps with durations a, b, a. Adjacent V
        # kicks commute, so only four position-space factors are needed.
        a = w * dt_fs / AUTIME
        b = (1 - 2 * w) * dt_fs / AUTIME
        outside = np.exp(-0.5j * a * self.V)
        inside = np.exp(-0.5j * (a + b) * self.V)
        kin_a = np.exp(-1j * a * self.T)
        kin_b = np.exp(-1j * b * self.T)

        def step(psi):
            z = outside * self._state(psi)
            for kinetic, kick in ((kin_a, inside), (kin_b, inside), (kin_a, outside)):
                z = kick * _sine(kinetic * _sine(z))
            return z

        return step


class SinePlane(_SineBox):
    """Dirichlet box with interior u, v nodes in angstrom and energies in hartree.

    The wavefunction lives on the open rectangle. Each wall is one spacing
    past the last interior node. Integration uses atomic units internally.
    """

    def __init__(self, u, v, potential, mh=MH, mbe=MBE):
        self.u = _axis(u)
        self.v = _axis(v)
        if self.u[0] <= 0:
            raise ValueError("Expected positive half separation")
        raw = np.asarray(potential)
        if (
            raw.shape != (self.u.size, self.v.size)
            or raw.dtype.kind not in "iuf"
            or not np.isfinite(raw).all()
        ):
            raise ValueError("Expected real finite potential on all the interior nodes")
        self.V = raw.astype(float)
        self.R, self.b = coordinates(self.u[:, None], self.v[None, :])
        self.area = (self.u[1] - self.u[0]) * (self.v[1] - self.v[0])
        mu, mv = masses(mh, mbe)
        self.T = _frequencies(self.u, mu)[:, None] + _frequencies(self.v, mv)[None, :]

    def gaussian(self, r0=1.35, b0=4.0, sr=0.028, sb=6.0):
        """Real initial amplitude. Density widths are in angstrom and degrees.

        The packet is specified relative to dR db. Divide the amplitude by
        sqrt(R/2) for du dv, with b in radians. Normalize only once.
        """
        if not np.isfinite([r0, b0, sr, sb]).all() or min(r0, sr, sb) <= 0 or abs(b0) >= 180:
            raise ValueError("Invalid packet center or density width")
        d2 = ((self.R - r0) / sr) ** 2 + ((self.b - np.deg2rad(b0)) / np.deg2rad(sb)) ** 2
        state = np.exp(-0.25 * d2) * np.sqrt(2 * self.area / self.R)
        norm = np.linalg.norm(state)
        if not 0 < norm < np.inf:
            raise ValueError("Unresolved wave packet")
        return (state / norm).astype(complex)
