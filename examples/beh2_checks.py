"""Independent finite-basis energy and overlap checks for neutral BeH2."""

from math import comb

import numpy as np

_N = 7
_ELECTRONS = (3, 3)
_STRINGS = comb(_N, 3)
_DIM = _STRINGS**2
_DEGENERACY = 1e-10


def _molecule(frame):
    mol = frame.mol
    if (
        mol.nelec != _ELECTRONS
        or mol.nao_nr() != _N
        or mol.basis != "sto-3g"
        or not np.array_equal(mol.atom_charges(), [4, 1, 1])
    ):
        raise ValueError("expected neutral BeH2 in Be,H,H order and the STO-3G basis")
    return mol


def _coefficients(frame):
    mol = _molecule(frame)
    mo, roots = np.asarray(frame.mo), np.asarray(frame.roots)
    if (
        mo.shape != (_N, _N)
        or mo.dtype.kind != "f"
        or not np.isfinite(mo).all()
        or roots.ndim != 3
        or roots.shape[1:] != (_STRINGS, _STRINGS)
        or not len(roots)
        or roots.dtype.kind != "f"
        or not np.isfinite(roots).all()
    ):
        raise ValueError("invalid real orbital or CI coefficients")
    flat = roots.reshape(len(roots), -1)
    if not np.allclose(
        mo.T @ mol.intor_symmetric("int1e_ovlp") @ mo, np.eye(_N), rtol=0, atol=1e-9
    ) or not np.allclose(flat @ flat.T, np.eye(len(roots)), rtol=0, atol=1e-9):
        raise ValueError("nonorthonormal orbital or CI coefficients")
    return mo, roots


def cross_check(left, right):
    """Return the full cross-geometry block via PySCF's CI orbital transformation."""
    from pyscf import fci, gto

    a, bra = _coefficients(left)
    b, ket = _coefficients(right)
    metric = a.T @ gto.intor_cross("int1e_ovlp", left.mol, right.mol) @ b
    if not np.isfinite(metric).all() or np.linalg.svd(metric, compute_uv=False)[0] > 1 + 1e-9:
        raise ValueError("invalid mixed orbital metric")
    # Transform each bra just once, including when the two root counts differ.
    transformed = np.stack(
        [fci.addons.transform_ci_for_orbital_rotation(c, _N, _ELECTRONS, metric) for c in bra]
    )
    block = transformed.reshape(len(bra), -1) @ ket.reshape(len(ket), -1).T
    if not np.isfinite(block).all() or np.linalg.svd(block, compute_uv=False)[0] > 1 + 1e-9:
        raise ValueError("invalid reference overlap")
    return block


def _hamiltonian(mol):
    """Apply direct_spin1 to each unit determinant in a Löwdin AO basis."""
    from pyscf import ao2mo, fci, scf

    lam, v = np.linalg.eigh(mol.intor_symmetric("int1e_ovlp"))
    if not np.isfinite(lam).all() or lam.min() <= 1e-10:
        raise ValueError("singular AO metric")
    c = (v / np.sqrt(lam)) @ v.T
    h1 = c.T @ scf.hf.get_hcore(mol) @ c
    eri = ao2mo.kernel(mol, c)
    h2 = fci.direct_spin1.absorb_h1e(h1, eri, _N, _ELECTRONS, 0.5)
    links = fci.cistring.gen_linkstr_index_trilidx(range(_N), _ELECTRONS[0])
    h = np.empty((_DIM, _DIM))
    unit = np.zeros((_STRINGS, _STRINGS))
    for j in range(_DIM):
        unit.flat[j] = 1
        h[:, j] = fci.direct_spin1.contract_2e(
            h2, unit, _N, _ELECTRONS, link_index=(links, links)
        ).ravel()
        unit.flat[j] = 0
    if not np.isfinite(h).all() or not np.allclose(h, h.T, atol=1e-10, rtol=0):
        raise RuntimeError("invalid mixed-spin Hamiltonian")
    return h


def _singlets(e, v, sv):
    """Resolve S² in each complete degenerate multiplet, including mixed-spin ties."""
    if (
        e.ndim != 1
        or v.ndim != 2
        or v.shape[1] != len(e)
        or sv.shape != v.shape
        or not all(np.isfinite(x).all() for x in (e, v, sv))
        or np.any(np.diff(e) < 0)
        or not np.allclose(v.T @ v, np.eye(len(e)), atol=1e-9, rtol=0)
    ):
        raise ValueError("invalid mixed-spin eigensystem")
    out = []
    for group in np.split(np.arange(len(e)), np.flatnonzero(np.diff(e) > _DEGENERACY) + 1):
        x, y = v[:, group], sv[:, group]
        projected = x.T @ y
        spin, u = np.linalg.eigh((projected + projected.T) / 2)
        # A plausible expectation value alone need not describe a pure spin state.
        if (
            np.max(np.linalg.norm(y @ u - (x @ u) * spin, axis=0)) > 1e-7
            or np.min(abs(spin[:, None] - [0, 2, 6, 12]), axis=1).max() > 1e-7
        ):
            raise RuntimeError("unresolved spin or incomplete eigenspace")
        out.extend(e[group] @ (u[:, abs(spin) < 1e-7] ** 2))
    return np.sort(out)


def mixed_spin_check(frame):
    """Compare all requested singlet energies in hartree using the full M_s=0 sector.

    Rebuild one- and two-electron integrals in an independently orthogonalized
    basis. The only fitted-frame inputs used are the molecule and total energies.
    Exclude a potentially truncated final energy cluster before classifying spin.
    """
    from pyscf import fci
    from scipy.linalg import eigh

    mol = _molecule(frame)
    expected = np.asarray(frame.energies)
    if (
        expected.ndim != 1
        or expected.dtype.kind != "f"
        or not 1 <= len(expected) <= _DIM - comb(_N, 2) * comb(_N, 4)
        or not np.isfinite(expected).all()
        or np.any(np.diff(expected) < 0)
    ):
        raise ValueError("expected ordered finite singlet energies")
    h = _hamiltonian(mol)
    count = min(_DIM, max(32, 3 * len(expected)))
    while True:
        e, v = eigh(h, subset_by_index=(0, count - 1))
        if count < _DIM:
            gaps = np.flatnonzero(np.diff(e) > _DEGENERACY)
            stop = int(gaps[-1] + 1) if gaps.size else 0
            e, v = e[:stop], v[:, :stop]
        if len(e) >= len(expected):
            if np.max(np.linalg.norm(h @ v - v * e, axis=0)) > 1e-8:
                raise RuntimeError("large mixed-spin eigen-residual")
            sv = np.column_stack(
                [
                    fci.spin_op.contract_ss(q.reshape(_STRINGS, _STRINGS), _N, _ELECTRONS).ravel()
                    for q in v.T
                ]
            )
            values = _singlets(e, v, sv)
            if len(values) >= len(expected):
                reference = values[: len(expected)] + mol.energy_nuc()
                return float(np.max(abs(reference - expected)))
        if count == _DIM:
            raise RuntimeError("insufficient singlets in the complete mixed-spin spectrum")
        count = min(_DIM, 2 * count)
