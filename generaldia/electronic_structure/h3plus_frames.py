"""Complete two-electron singlet frames with physical cross-AO overlaps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .pyscf_backend import _atoms, _integer
from .singlet_oracle import _singlet_solution

_BASES = ("sto-3g", "6-31g")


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
    return two_electron_frame((1, 1, 1), xyz, basis, charge=1)


def two_electron_frame(
    atomic_numbers: ArrayLike, xyz: ArrayLike, basis: str, *, charge: int
) -> SingletFrame:
    """Diagonalize the two-electron singlet problem in ordered AO products.

    Supply N atomic numbers (1-20) in a consistent order, (N,3) coordinates
    in Å, basis "sto-3g" or "6-31g" and an integer molecular charge in units
    of e. Returns all m(m+1)/2 singlets for m spatial AOs. Dipoles exclude
    the nuclear term.
    Raises ValueError for invalid geometries, unsupported basis or electron
    count, or more than eight AOs. PySCF is needed only for physical integrals.
    """
    if not isinstance(basis, str) or basis not in _BASES:
        raise ValueError("expected sto-3g or 6-31g")
    numbers = np.asarray(atomic_numbers)
    points = np.asarray(xyz)
    charge = _integer(charge, "charge")
    if numbers.ndim != 1 or not 2 <= numbers.size <= 8:
        raise ValueError("expected 2-8 atomic numbers for the small singlet solver")
    kind = "proton" if numbers.dtype.kind in "iuf" and np.all(numbers == 1) else "nuclear"
    if (
        points.shape != (numbers.size, 3)
        or points.dtype.kind not in "iuf"
        or not np.isfinite(points).all()
    ):
        raise ValueError(f"expected finite real (N,3) {kind} coordinates")
    points = points.astype(np.float64, copy=False)
    if len(np.unique(points, axis=0)) != numbers.size:
        raise ValueError(f"expected distinct {kind} positions")
    atoms = _atoms(numbers, points)
    if int(numbers.sum()) - charge != 2:
        raise ValueError("the atomic numbers and charge must give exactly two electrons")

    from pyscf import gto

    mol = gto.M(atom=atoms, basis=basis, unit="Angstrom", charge=charge, spin=0, verbose=0)
    if not 2 <= mol.nao_nr() <= 8:
        raise ValueError("expected 2-8 atomic orbitals")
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


def _frame_identity(frame: SingletFrame) -> tuple[int, ...]:
    """Validate a singlet frame and return its ordered nuclear charges.

    Net charge is fixed uniquely by this sequence and the electron count.
    """
    if not isinstance(frame, SingletFrame):
        raise TypeError("expected SingletFrame instances")
    mol = frame.mol
    numbers = tuple(map(int, mol.atom_charges()))
    if mol.spin != 0 or sum(numbers) - _integer(mol.charge, "charge") != 2:
        raise ValueError("expected a two-electron, spin-zero molecule")
    m = mol.nao_nr()
    if mol.basis not in _BASES or not 2 <= m <= 8:
        raise ValueError("unsupported orbital basis or AO dimension")
    c = frame.coefficients
    if c.shape != (m * m, len(frame.energies)) or not 1 <= c.shape[1] <= m * (m + 1) // 2:
        raise ValueError("inconsistent singlet coefficients and orbital dimensions")
    if c.dtype.kind not in "iuf" or not np.isfinite(c).all():
        raise ValueError("expected finite real singlet coefficients")
    return numbers


def frame_overlap(left: SingletFrame, right: SingletFrame) -> NDArray[np.float64]:
    """Return <m_left|n_right> for every state, without aligning electronic gauges.

    The normalized spin singlet contributes one. Each electron contributes
    one mixed AO overlap to the ordered spatial product. Even complete
    singlet spaces at different geometries need not span the same space.
    A rectangular comparison across bases is allowed for the same ordered
    nuclei. Raise ValueError for inconsistent molecular identities, dimensions
    or overlaps. Callers must preserve labels of identical nuclei.
    """
    if _frame_identity(left) != _frame_identity(right):
        raise ValueError("expected the same molecule and atom order")
    from pyscf import gto

    cross = gto.intor_cross("int1e_ovlp", left.mol, right.mol)
    if (
        cross.shape != (left.mol.nao_nr(), right.mol.nao_nr())
        or not np.isrealobj(cross)
        or not np.isfinite(cross).all()
    ):
        raise ValueError("expected a finite real cross-AO overlap")
    s = left.coefficients.T @ np.kron(cross, cross) @ right.coefficients
    if not np.isfinite(s).all() or np.linalg.svd(s, compute_uv=False)[0] > 1 + 1e-9:
        raise ValueError("singlet-frame overlap must be a finite contraction")
    return s
