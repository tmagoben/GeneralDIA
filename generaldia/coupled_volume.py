"""Three-coordinate multistate sine-DVR with orthogonal electronic transport."""

from __future__ import annotations

import numpy as np

from .beh2_dynamics import AUTIME, _axis, _frequencies, masses
from .coupled_plane import _real, line_geometry, mv, trans


def _line(overlap, axis, grid, mass):
    """Form a line frame and metric with two transverse batch dimensions."""
    # line_geometry takes the open grid along the line and first transverse
    # axis. The remaining transverse dimension still contains both walls.
    q, g = line_geometry(overlap.swapaxes(0, axis), 0, grid[1] - grid[0], mass)
    return (
        q[:, :, 1:-1].swapaxes(0, axis).copy(),
        g[:, :, 1:-1].swapaxes(0, axis).copy(),
    )


def _sine(z, axis):
    """Transform a private scratch array in place where possible."""
    from scipy.fft import dst

    return dst(z, type=1, axis=axis, norm="ortho", overwrite_x=True, workers=1)


class CoupledVolume:
    """Coupled electronic states on a hard-wall box in BeH2 coordinates.

    Supply increasing, uniformly spaced axes in angstrom including the walls.
    The potential h has shape (nu, nv, na, k, k), in hartree. Each physical
    link array has one fewer node along its axis and stores the overlap
    <Phi_i | Phi_{i+1}>. Real local electronic frames may rotate or reflect
    independently at each node. Their polar factors transport coefficients
    and their lost overlap gives a positive external-state metric correction.

    Complex nuclear amplitudes have shape (nu-2, nv-2, na-2, k) and include
    square roots of the quadrature weights. The H-H direction stays fixed.
    The masses of the two midpoint displacements v and a are equal.
    """

    def __init__(self, u, v, a, h, su, sv, sa, *, metric=True):
        u, v, a = map(_axis, (u, v, a))
        grids = (u, v, a)
        if min(map(len, grids)) < 4 or u[1] <= 0:
            raise ValueError("Need two interior points per axis and positive half separations")
        if not isinstance(metric, (bool, np.bool_)):
            raise ValueError("Expected a Boolean metric switch")
        h = _real(h)
        sizes = tuple(map(len, grids))
        if h.ndim != 5 or h.shape[-1] == 0 or h.shape != (*sizes, h.shape[-1], h.shape[-1]):
            raise ValueError("Expected a square electronic matrix at each grid point")
        if not np.allclose(h, trans(h), rtol=0, atol=1e-11):
            raise ValueError("Expected a symmetric potential")
        k = h.shape[-1]
        self.u, self.v, self.a = (x[1:-1].copy() for x in grids)
        self.shape = (*(n - 2 for n in sizes), k)
        self.g = np.zeros((*self.shape, k))
        frames = []
        mu, mid = masses()
        for i, (grid, links, mass) in enumerate(
            zip(grids, (su, sv, sa), (mu, mid, mid), strict=True)
        ):
            links = _real(links)
            dims = list(sizes)
            dims[i] -= 1
            if links.shape != (*dims, k, k):
                raise ValueError("Expected forward links on each line including wall links")
            frame, correction = _line(links, i, grid, mass)
            frames.append(frame)
            self.g += correction
        self.qu, self.qv, self.qa = frames
        self.h = h[1:-1, 1:-1, 1:-1].copy()
        if metric:
            self.h += self.g
        self.w, self.vec = np.linalg.eigh(self.h)
        self.tu = _frequencies(self.u, mu)[:, None, None, None]
        self.tv = _frequencies(self.v, mid)[None, :, None, None]
        self.ta = _frequencies(self.a, mid)[None, None, :, None]
        # Adjacent kinetic steps can change directly between line frames.
        self.uv = self.qv @ trans(self.qu)
        self.va = self.qa @ trans(self.qv)

    def check(self, z):
        """Return finite amplitudes on the interior grid."""
        z = np.asarray(z)
        if z.shape != self.shape or z.dtype.kind not in "iufc" or not np.isfinite(z).all():
            raise ValueError("Expected finite electronic amplitudes on the open volume")
        return z

    def energy(self, z):
        """Return <z|H|z> in hartree with the chosen metric convention."""
        z = self.check(z)
        total = np.vdot(z, mv(self.h, z)).real
        for axis, (rotation, energy) in enumerate(
            ((self.qu, self.tu), (self.qv, self.tv), (self.qa, self.ta))
        ):
            total += np.sum(energy * abs(_sine(mv(rotation, z), axis)) ** 2)
        return float(total)

    def stepper(self, dt_fs, order=4):
        """Return one reversible split step. Use negative time for the inverse."""
        if (
            isinstance(dt_fs, (bool, np.bool_))
            or not isinstance(dt_fs, (int, float, np.integer, np.floating))
            or not np.isfinite(dt_fs)
            or dt_fs == 0
            or not isinstance(order, (int, np.integer))
            or order not in (2, 4)
        ):
            raise ValueError("Use a nonzero finite step in fs and order 2 or 4")
        dt = float(dt_fs) / AUTIME
        c = 1 / (2 - 2 ** (1 / 3))
        durations = (dt,) if order == 2 else (c * dt, (1 - 2 * c) * dt, c * dt)

        def kick(t):
            return (self.vec * np.exp(-1j * t * self.w)[..., None, :]) @ trans(self.vec)

        # Each symmetric substep has order W,u,v,a,v,u,W. Merge adjacent
        # half kicks across substeps and include rotations in the kicks.
        start = self.qu @ kick(durations[0] / 2)
        end = trans(start)
        middle = self.qu @ kick(sum(durations[:2]) / 2) @ trans(self.qu) if order == 4 else None
        factors = [
            (np.exp(-0.5j * t * self.tu), np.exp(-0.5j * t * self.tv), np.exp(-1j * t * self.ta))
            for t in durations
        ]
        vu, av = trans(self.uv), trans(self.va)

        def kinetic(z, axis, phase):
            coeff = _sine(z, axis)
            coeff *= phase
            return _sine(coeff, axis)

        def step(z):
            z = mv(start, self.check(z))
            for i, (ku, kv, ka) in enumerate(factors):
                if i:
                    z = mv(middle, z)
                z = kinetic(z, 0, ku)
                z = kinetic(mv(self.uv, z), 1, kv)
                z = kinetic(mv(self.va, z), 2, ka)
                z = kinetic(mv(av, z), 1, kv)
                z = kinetic(mv(vu, z), 0, ku)
            return mv(end, z)

        return step
