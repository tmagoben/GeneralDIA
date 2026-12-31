"""Complete two-electron H3+ singlet frames with physical cross-AO overlaps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .singlet_oracle import _singlet_solution


@dataclass(frozen=True)
class SingletFrame:
    """States in columns of ordered AO products, including both electron orders.

    Energies include nuclear repulsion (hartree). Dipoles are electronic
    only (e*bohr), matching the dense transition-band oracle.
    """

    energies: NDArray[np.float64]
    dipoles: NDArray[np.float64]
    mol: Any
    coefficients: NDArray[np.float64]


def singlet_frame(xyz: ArrayLike, basis: str) -> SingletFrame:
    """Return all six STO-3G or 21 6-31G singlet states at a geometry in angstrom."""
    points = np.asarray(xyz)
    if basis not in ("sto-3g", "6-31g"):
        raise ValueError("expected sto-3g or 6-31g")
    if points.shape != (3, 3) or points.dtype.kind not in "iuf" or not np.isfinite(points).all():
        raise ValueError("expected finite real (3,3) proton coordinates")
    points = points.astype(np.float64, copy=False)
    if len(np.unique(points, axis=0)) != 3:
        raise ValueError("protons must occupy distinct positions")

    from pyscf import gto

    mol = gto.M(
        atom=[("H", p) for p in points], basis=basis, unit="Angstrom", charge=1, spin=0, verbose=0
    )
    with mol.with_common_orig((0.0, 0.0, 0.0)):
        position = mol.intor("int1e_r", comp=3)
    energies, dipoles, states, x = _singlet_solution(
        mol.intor_symmetric("int1e_ovlp"),
        mol.intor_symmetric("int1e_kin") + mol.intor_symmetric("int1e_nuc"),
        mol.intor("int2e", aosym="s1"),
        position,
        mol.energy_nuc(),
    )
    return SingletFrame(energies, dipoles, mol, np.kron(x, x) @ states)


def frame_overlap(left: SingletFrame, right: SingletFrame) -> NDArray[np.float64]:
    """Return <m_left|n_right> for every state, without aligning electronic gauges.

    The normalized spin singlet contributes one. Each electron contributes
    one mixed AO overlap to the ordered spatial product. Even complete
    singlet spaces at different geometries need not span the same space.
    """
    if not isinstance(left, SingletFrame) or not isinstance(right, SingletFrame):
        raise TypeError("expected two SingletFrame instances")
    from pyscf import gto

    cross = gto.intor_cross("int1e_ovlp", left.mol, right.mol)
    if not np.isrealobj(cross) or not np.isfinite(cross).all():
        raise ValueError("expected a finite real cross-AO overlap")
    s = left.coefficients.T @ np.kron(cross, cross) @ right.coefficients
    if not np.isfinite(s).all() or np.linalg.svd(s, compute_uv=False)[0] > 1 + 1e-9:
        raise ValueError("singlet-frame overlap must be a finite contraction")
    return s
