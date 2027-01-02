"""Independent contractions and a mixed-spin solver check for the LiH scan."""

import numpy as np


def cross_check(left, right, k=4):
    """Use PySCF's CI transformation on the same roots and mixed AO metric."""
    from pyscf import fci, gto

    if type(k) is not int or not 1 <= k <= min(len(left.roots), len(right.roots)):
        raise ValueError("expected enough roots for the requested overlap block")
    mol, other = left.mol, right.mol
    if (
        mol.nelec != other.nelec
        or mol.basis != other.basis
        or not np.array_equal(mol.atom_charges(), other.atom_charges())
    ):
        raise ValueError("expected matching ordered nuclei, electrons and basis")
    metric = left.mo.T @ gto.intor_cross("int1e_ovlp", mol, other) @ right.mo
    block = np.array(
        [
            [fci.addons.overlap(a, b, mol.nao_nr(), mol.nelec, s=metric) for b in right.roots[:k]]
            for a in left.roots[:k]
        ]
    )
    if not np.isfinite(block).all():
        raise ValueError("nonfinite reference overlap")
    return block


def _five_singlets(energies, spin):
    """A four-electron eigenstate has S(S+1) equal to 0, 2 or 6."""
    e, ss = np.asarray(energies), np.asarray(spin)
    if e.shape != (12,) or ss.shape != e.shape or not np.isfinite(e).all():
        raise ValueError("expected twelve finite mixed-spin roots")
    distance = np.min(abs(ss[:, None] - [0, 2, 6]), axis=1)
    if not np.all(distance <= 1e-7):
        raise ValueError("unresolved spin in the independent calculation")
    selected = np.sort(e[abs(ss) <= 1e-7])
    if len(selected) < 5:
        raise ValueError("fewer than five singlets in the mixed-spin scan")
    return selected[:5]


def spin_check(frame):
    """Compare the first five total singlet energies, returning max error in hartree.

    Retain the input molecule and complete orbital basis. Recompute the
    integrals and solve the full M_s=0 problem without a spin penalty or
    any input CI vectors. This checks consistency within one finite basis.
    """
    from pyscf import ao2mo, fci, scf

    mol, mo = frame.mol, frame.mo
    expected = np.asarray(frame.energies[:5])
    if mol.nelec != (2, 2) or expected.shape != (5,) or not np.isfinite(expected).all():
        raise ValueError("expected a four-electron frame with five singlet energies")
    solver = fci.direct_spin1.FCI(mol)
    solver.nroots, solver.conv_tol = 12, 1e-13
    solver.max_cycle, solver.max_space = 150, 40
    norb = mol.nao_nr()
    e, roots = solver.kernel(
        mo.T @ scf.hf.get_hcore(mol) @ mo,
        ao2mo.kernel(mol, mo),
        norb,
        mol.nelec,
        ecore=mol.energy_nuc(),
    )
    if not np.all(solver.converged) or len(roots) != 12:
        raise RuntimeError("mixed-spin LiH calculation failed to converge all twelve roots")
    ss = [solver.spin_square(r, norb, mol.nelec)[0] for r in roots]
    return float(np.max(abs(_five_singlets(e, ss) - expected)))
