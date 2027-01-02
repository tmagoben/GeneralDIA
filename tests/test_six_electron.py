"""Validate the restricted singlet space and three-occupied determinant contractions."""

from dataclasses import replace
from itertools import combinations
from math import comb
from types import SimpleNamespace

import numpy as np
import pytest

from generaldia.electronic_structure.determinant_frames import (
    _six_electron_singlets,
    _solve_six,
    determinant_frame,
)
from generaldia.electronic_structure.determinant_overlaps import (
    DeterminantColumnReader,
    _exterior,
    determinant_overlap,
)


@pytest.mark.parametrize("n", range(3, 8))
def test_singlet_dimension_and_orthonormality(n):
    q = _six_electron_singlets(n)
    size = comb(n, 3) ** 2
    singlets = size - comb(n, 4) * comb(n, 2)
    assert q.shape == (size, singlets) and not q.flags.writeable
    np.testing.assert_allclose(q.T @ q, np.eye(singlets), atol=1e-12, rtol=0)


def test_size_and_rank_guards(monkeypatch):
    with pytest.raises(ValueError, match="three to seven"):
        _six_electron_singlets(8)
    with pytest.raises(ValueError, match="occupied orbitals"):
        _exterior(np.eye(7), 4)
    # Exercise the uncached calculation so a corrupted QR cannot be reused.
    monkeypatch.setattr(np.linalg, "qr", lambda *a, **kw: (np.eye(16), np.zeros((16, 6))))
    with pytest.raises(RuntimeError, match="rank deficient"):
        _six_electron_singlets.__wrapped__(4)


@pytest.mark.parametrize("n", [3, 5, 7])
def test_three_occupied_exterior_matches_minors_and_composition(n):
    rng = np.random.default_rng(180 + n)
    a = rng.normal(size=(n, n))
    b = np.linalg.qr(rng.normal(size=(n, n)))[0]
    ids = sorted(combinations(range(n), 3), key=lambda t: sum(1 << i for i in t))
    expected = np.array([[np.linalg.det(a[np.ix_(i, j)]) for j in ids] for i in ids])
    np.testing.assert_allclose(_exterior(a, 3), expected, atol=1e-13, rtol=0)
    np.testing.assert_allclose(
        _exterior(a @ b, 3), expected @ _exterior(b, 3), atol=1e-13, rtol=1e-13
    )
    np.testing.assert_allclose(
        _exterior(b, 3).T @ _exterior(b, 3), np.eye(len(ids)), atol=1e-13, rtol=0
    )


@pytest.fixture(scope="module")
def backend():
    pyscf = pytest.importorskip("pyscf")
    old = pyscf.lib.num_threads()
    try:
        pyscf.lib.num_threads(1)
        yield pyscf
    finally:
        pyscf.lib.num_threads(old)


def _geometry(bend):
    return [[0, 0, 0], [bend, 0, 1.32], [bend, 0, -1.32]]


@pytest.fixture(scope="module")
def frames(backend):
    return [
        determinant_frame([4, 1, 1], _geometry(x), "sto-3g", charge=0, n_states=7)
        for x in (0.0, 0.25)
    ]


@pytest.mark.optional
def test_spin_zero_general_basis_vectors(backend):
    from pyscf import fci

    rng = np.random.default_rng(690)
    for n in range(3, 8):
        q = _six_electron_singlets(n)
        d = comb(n, 3)
        ci = (q @ rng.standard_normal(q.shape[1])).reshape(d, d)
        ci /= np.linalg.norm(ci)
        applied = fci.spin_op.contract_ss(ci, n, (3, 3))
        np.testing.assert_allclose(applied, 0, atol=1e-12, rtol=0)


@pytest.mark.optional
def test_be_h2_roots_exclude_interleaved_quintet(frames):
    from pyscf import ao2mo, fci, scf

    for frame in frames:
        mol, mo = frame.mol, frame.mo
        assert frame.roots.shape == (7, 35, 35)
        assert frame.residuals.max() <= 1e-10 and abs(frame.spin_square).max() <= 1e-10
        # The full M_S=0 spectrum includes a low-lying quintet. An
        # alpha-beta exchange check alone would admit it as a singlet.
        solver = fci.direct_spin1.FCI(mol)
        solver.pspace_size = 1225
        e, ci = solver.kernel(
            mo.T @ scf.hf.get_hcore(mol) @ mo,
            ao2mo.kernel(mol, mo),
            7,
            mol.nelec,
            nroots=24,
            ecore=mol.energy_nuc(),
        )
        ss = np.array([solver.spin_square(c, 7, mol.nelec)[0] for c in ci])
        assert np.all(solver.converged) and len(ci) == 24
        assert np.any((abs(ss - 6) < 1e-7) & (e < frame.energies[-1]))
        np.testing.assert_allclose(e[abs(ss) < 1e-7][:7], frame.energies, atol=1e-10, rtol=0)
    gaps = np.diff(frames[0].energies)
    assert abs(gaps[[1, 3]]).max() < 1e-9
    assert gaps[[0, 2, 4]].min() > 0.01
    assert np.diff(frames[1].energies)[[1, 3]].min() > 0.0001


@pytest.mark.optional
def test_be_h2_physical_overlap_against_pyscf(frames):
    from pyscf import fci, gto

    a, b = frames
    s = a.mo.T @ gto.intor_cross("int1e_ovlp", a.mol, b.mol) @ b.mo
    expected = np.array(
        [[fci.addons.overlap(v, w, 7, a.mol.nelec, s=s) for w in b.roots] for v in a.roots]
    )
    np.testing.assert_allclose(determinant_overlap(a, b), expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(determinant_overlap(b, a), expected.T, rtol=0, atol=1e-12)
    reader = DeterminantColumnReader(frames, 5)
    np.testing.assert_allclose(reader(1)[0], expected[:5, :5], rtol=0, atol=1e-12)
    np.testing.assert_allclose(reader(0)[1], expected[:5, :5].T, rtol=0, atol=1e-12)
    assert reader.pairs == 1


@pytest.mark.optional
def test_six_electron_guards_precede_large_matrix_work(frames, monkeypatch):
    from pyscf import fci, scf

    def fail(*args, **kwargs):
        pytest.fail("attempted SCF for unsupported size")

    monkeypatch.setattr(scf, "RHF", fail)
    with pytest.raises(ValueError, match=r"seven spatial orbitals.*sto-3g"):
        determinant_frame([4, 1, 1], _geometry(0), "6-31g", charge=0, n_states=7)
    with pytest.raises(ValueError, match="number of singlets"):
        determinant_frame([4, 1, 1], _geometry(0), "sto-3g", charge=0, n_states=491)
    mol = SimpleNamespace(atom_charges=lambda: [4, 1, 1], charge=0, spin=0, nao_nr=lambda: 13)
    with pytest.raises(ValueError, match="seven spatial orbitals"):
        determinant_overlap(replace(frames[0], mol=mol), frames[1])
    monkeypatch.setattr(fci.direct_spin1, "pspace", lambda *a, **kw: ([1, 0], None))
    with pytest.raises(RuntimeError, match="ordered determinant"):
        _solve_six(None, None, 4, 1, 0)
