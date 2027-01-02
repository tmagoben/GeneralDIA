"""Direct even-even singlets in orthogonalized orbitals, PySCF determinant order."""

from functools import lru_cache

import numpy as np
from pyscf import ao2mo, fci, gto, scf

from generaldia.beh2_dynamics import MBE, MH
from generaldia.electronic_structure.determinant_frames import (
    _six_electron_singlets,
    _strings,
)

ALPHA = 2 * MH / (2 * MH + MBE)
E0 = -15.595246751245046


def chars(mask):
    signs = np.array([(-1) ** ((s & mask).bit_count()) for s in _strings(7, 3)])
    return np.outer(signs, signs).ravel()


@lru_cache
def basis():
    # even under reflection of y (py) and of z (pz and antisymmetric H pair)
    indices = np.where((chars(1 << 3) > 0) & (chars(1 << 4 | 1 << 6) > 0))[0]
    B = _six_electron_singlets(7)[indices]
    e, U = np.linalg.eigh(B @ B.T)
    if np.max(abs(e - np.rint(e))) >= 1e-9:
        raise ValueError("Spin and spatial projectors do not commute")
    return indices, np.ascontiguousarray(U[:, e > 0.5])


def mol_at(u, v):
    xyz = [
        (4, [-ALPHA * v, 0, 0]),
        (1, [(1 - ALPHA) * v, 0, -u]),
        (1, [(1 - ALPHA) * v, 0, u]),
    ]
    return gto.M(atom=xyz, unit="Angstrom", basis="sto-3g", spin=0, verbose=0)


def coeff(mol):
    S = mol.intor_symmetric("int1e_ovlp")
    C = np.eye(7)
    C[5:, 5:] = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    s, U = np.linalg.eigh(C.T @ S @ C)
    if min(s) < 1e-7:
        raise ValueError("AO rank")
    return C @ ((U / np.sqrt(s)) @ U.T)


def solve(u, v, n=5):
    mol = mol_at(u, v)
    c = coeff(mol)
    h = c.T @ scf.hf.get_hcore(mol) @ c
    eri = ao2mo.kernel(mol, c)
    idx, U = basis()
    diag = fci.direct_spin1.make_hdiag(h, eri, 7, (3, 3))
    hd = np.full_like(diag, np.inf)
    hd[idx] = diag[idx]
    addresses, H = fci.direct_spin1.pspace(h, eri, 7, (3, 3), hdiag=hd, np=len(idx))
    order = np.argsort(addresses)
    if not np.array_equal(addresses[order], idx):
        raise ValueError("Bad sector")
    H = H[np.ix_(order, order)]
    F = U.T @ (H @ U)
    e, a = np.linalg.eigh((F + F.T) / 2)
    roots = np.zeros((n, 1225))
    roots[:, idx] = (U @ a[:, :n]).T
    err = np.linalg.norm(H @ roots[:, idx].T - roots[:, idx].T * e[:n], axis=0).max()
    if err > 1e-9:
        raise ValueError("FCI residual")
    return e[:n] + mol.energy_nuc() - E0, roots.reshape(n, 35, 35), c, err
