"""Small all-electron real singlet FCI frames in PySCF determinant order."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from math import comb
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .pyscf_backend import _atoms, _integer


@dataclass(frozen=True)
class DeterminantFrame:
    """Total energies and FCI eigenvectors for one geometry.

    mo contains orthonormal spatial orbitals in columns of the AO basis.
    roots[k, a, b] uses PySCF alpha and beta string indices a and b.
    Energies include nuclear repulsion and, like the residual norms, are
    in hartree. spin_square contains dimensionless S² expectations.
    """

    energies: NDArray[np.float64]
    mol: Any
    mo: NDArray[np.float64]
    roots: NDArray[np.float64]
    spin_square: NDArray[np.float64]
    residuals: NDArray[np.float64]


def _array(values: ArrayLike, shape: tuple[int, ...]) -> NDArray[np.float64]:
    a = np.asarray(values)
    if a.shape != shape or a.dtype.kind != "f" or not np.isfinite(a).all():
        raise RuntimeError(f"expected a finite real solver array of shape {shape}")
    return np.ascontiguousarray(a, dtype=np.float64)


def _strings(n: int, p: int) -> list[int]:
    """Occupied orbital bit strings in increasing PySCF address order."""
    return sorted(sum(1 << i for i in group) for group in combinations(range(n), p))


@lru_cache(maxsize=5)
def _six_electron_singlets(n: int) -> NDArray[np.float64]:
    """An orthonormal basis for ker(S+) at M_S=0, cached by spatial dimension.

    Only spin-zero states are annihilated by raising from M_S=0. Each
    M_S=1 state can be reached, so the raising matrix has full row rank.
    Alpha occupations precede beta occupations in each determinant.
    """
    if not 3 <= n <= 7:
        raise ValueError("six-electron singlets require three to seven spatial orbitals")
    alpha = {s: i for i, s in enumerate(_strings(n, 4))}
    beta = {s: i for i, s in enumerate(_strings(n, 2))}
    strings = _strings(n, 3)
    m = len(alpha) * len(beta)
    raising = np.zeros((m, len(strings) ** 2))
    for ia, a in enumerate(strings):
        for ib, b in enumerate(strings):
            for i in range(n):
                bit = 1 << i
                if b & bit and not a & bit:
                    # a†(i,alpha) a(i,beta). The three alpha electrons
                    # contribute a constant sign in beta annihilation.
                    parity = 3 + (a & (bit - 1)).bit_count() + (b & (bit - 1)).bit_count()
                    row = alpha[a | bit] * len(beta) + beta[b ^ bit]
                    raising[row, ia * len(strings) + ib] = (-1) ** parity
    q, r = np.linalg.qr(raising.T, mode="complete")
    if np.any(abs(np.diag(r)) < 1e-10):
        raise RuntimeError("spin raising operator is rank deficient")
    basis = np.ascontiguousarray(q[:, m:])
    basis.setflags(write=False)
    return basis


def _solve_six(h1, eri, n, k, nuclear):
    """Diagonalize the full spin-zero restriction, avoiding quintet contamination."""
    from pyscf import fci

    basis = _six_electron_singlets(n)
    dim = basis.shape[0]
    addresses, full = fci.direct_spin1.pspace(h1, eri, n, (3, 3), np=dim)
    if not np.array_equal(addresses, np.arange(dim)):
        raise RuntimeError("expected complete ordered determinant Hamiltonian")
    h = basis.T @ (full @ basis)
    energies, vectors = np.linalg.eigh((h + h.T) / 2)
    d = comb(n, 3)
    roots = (basis @ vectors[:, :k]).T.reshape(k, d, d)
    return energies[:k] + nuclear, roots


def determinant_frame(
    atomic_numbers: ArrayLike, xyz: ArrayLike, basis: str, *, charge: int, n_states: int
) -> DeterminantFrame:
    """Solve the lowest requested singlet roots at ordered nuclear positions in Å.

    Use PySCF RHF orbitals and all electrons. Two- and four-electron
    cases admit up to eleven spatial orbitals. The dense six-electron
    spin projection admits seven. Supply integer charge in units of e. Invalid
    geometry, basis or dimensions raise ValueError. Unconverged, non-singlet
    or otherwise inconsistent solver outputs raise RuntimeError. Degenerate
    roots may rotate. Request an extra root to assess a retained boundary.
    """
    if not isinstance(basis, str) or basis not in ("sto-3g", "6-31g"):
        raise ValueError("expected sto-3g or 6-31g")
    charge = _integer(charge, "charge")
    k = _integer(n_states, "n_states", 1)
    atoms = _atoms(atomic_numbers, xyz)
    if not 2 <= len(atoms) <= 11 or len({coords for _, coords in atoms}) != len(atoms):
        raise ValueError("expected 2-11 distinct nuclear positions")
    if int(np.sum(atomic_numbers)) - charge not in (2, 4, 6):
        raise ValueError("expected a molecule with two, four or six electrons")

    from pyscf import ao2mo, fci, gto, scf

    mol = gto.M(atom=atoms, basis=basis, unit="Angstrom", charge=charge, spin=0, verbose=0)
    n, nelec = mol.nao_nr(), mol.nelec
    p = nelec[0]
    if p == 3 and n > 7:
        raise ValueError(
            f"six-electron FCI needs at most seven spatial orbitals, got {n}. "
            "Use a smaller basis such as sto-3g for BeH2."
        )
    if not p <= n <= 11:
        raise ValueError("expected at most eleven orbitals with room for the occupied pairs")
    d = comb(n, p)
    # Subtract the M_S=1 dimension from M_S=0 to count spin singlets.
    if k > d * d - comb(n, p - 1) * comb(n, p + 1):
        raise ValueError("n_states exceeds the number of singlets")

    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("RHF reference did not converge")
    mo = _array(mf.mo_coeff, (n, n))
    if not np.allclose(mo.T @ mf.get_ovlp() @ mo, np.eye(n), atol=1e-9, rtol=0):
        raise RuntimeError("nonorthonormal RHF orbitals")
    h1 = mo.T @ mf.get_hcore() @ mo
    eri = ao2mo.kernel(mol, mo)
    nuclear = mol.energy_nuc()
    solver = fci.direct_spin0.FCI(mol)
    if p == 3:
        e, ci = _solve_six(h1, eri, n, k, nuclear)
    else:
        solver.nroots = k
        solver.conv_tol, solver.conv_tol_residual = 1e-13, 1e-10
        solver.max_cycle, solver.max_space, solver.lindep = 150, 40, 1e-22
        e, ci = solver.kernel(h1, eri, n, nelec, ecore=nuclear)
        if not np.all(solver.converged):
            raise RuntimeError("FCI solver did not converge")
        if k == 1:
            ci = [ci]
    energies = _array(np.atleast_1d(e), (k,))
    roots = _array(ci, (k, d, d))
    order = np.argsort(energies, kind="stable")
    energies, roots = energies[order], roots[order]
    flat = roots.reshape(k, -1)
    if not np.allclose(flat @ flat.T, np.eye(k), atol=1e-9, rtol=0):
        raise RuntimeError("nonorthonormal FCI roots")

    # Spin exchange symmetry alone admits quintets for four or six electrons.
    # Check S² and the full fixed-M_S Hamiltonian action for every root.
    spin = _array([solver.spin_square(c, n, nelec)[0] for c in roots], (k,))
    if np.max(np.abs(spin)) > 1e-7:
        raise RuntimeError("non-singlet FCI root")
    h2 = fci.direct_spin1.absorb_h1e(h1, eri, n, nelec, 0.5)
    residuals = _array(
        [
            np.linalg.norm(fci.direct_spin1.contract_2e(h2, c, n, nelec) - (energy - nuclear) * c)
            for c, energy in zip(roots, energies, strict=True)
        ],
        (k,),
    )
    if residuals.max() > 1e-7:
        raise RuntimeError("FCI eigen-residual exceeds tolerance")
    for array in (energies, mo, roots, spin, residuals):
        array.setflags(write=False)
    return DeterminantFrame(energies, mol, mo, roots, spin, residuals)
