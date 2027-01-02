"""Planar BeH2 with two independent stretches in a fixed H-H orientation."""

import numpy as np

from .beh2_dynamics import MBE, MH, _axis, _frequencies, _SineBox, masses


def bond_lengths(u, v, a):
    """Be-H distances for the H atoms at midpoint displacements +u and -u."""
    return np.hypot(u + a, v), np.hypot(u - a, v)


class SineVolume(_SineBox):
    """Three interior grids in angstrom and a scalar potential in hartree.

    The H-H axis stays fixed. The Be to H-midpoint displacement has
    transverse component v and axial component a. States include square
    roots of quadrature weights and have array order (u, v, a).
    """

    def __init__(self, u, v, a, potential, mh=MH, mbe=MBE):
        self.u, self.v, self.a = map(_axis, (u, v, a))
        if self.u[0] <= 0:
            raise ValueError("Half separation must be positive")
        field = np.asarray(potential)
        if (
            field.shape != (len(self.u), len(self.v), len(self.a))
            or field.dtype.kind not in "fiu"
            or not np.isfinite(field).all()
        ):
            raise ValueError("Expected a finite real potential on the volume")
        self.V = field.astype(float)
        mu, mv = masses(mh, mbe)
        self.T = (
            _frequencies(self.u, mu)[:, None, None]
            + _frequencies(self.v, mv)[None, :, None]
            + _frequencies(self.a, mv)[None, None, :]
        )
        self.plus, self.minus = bond_lengths(
            self.u[:, None, None], self.v[None, :, None], self.a[None, None, :]
        )

    def gaussian(self, center, width):
        """Real product state in (u,v,a), with standard deviations of density."""
        z = np.ones(self.V.shape, complex)
        for name, values in (("center", center), ("width", width)):
            x = np.asarray(values)
            if x.shape != (3,) or x.dtype.kind not in "fiu" or not np.isfinite(x).all():
                raise ValueError(f"Need three finite {name} coordinates")
        for i, (axis, c, w) in enumerate(zip((self.u, self.v, self.a), center, width, strict=True)):
            if not axis[0] <= c <= axis[-1] or w <= 0:
                raise ValueError("Check packet center and width")
            shape = [1, 1, 1]
            shape[i] = len(axis)
            z *= np.exp(-0.25 * ((axis - c) / w) ** 2).reshape(shape)
        norm = np.linalg.norm(z)
        if not 0 < norm < np.inf:
            raise ValueError("Unresolved packet")
        return z / norm

    def axial_purity(self, psi):
        """Tr(rho_a squared) for a normalized state after tracing out u and v."""
        z = self._state(psi).reshape(-1, len(self.a))
        rho = z.T @ z.conj()
        return float(np.vdot(rho, rho).real)
