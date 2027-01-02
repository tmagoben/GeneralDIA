"""Exercise six-electron overlaps with exact AO embeddings and no integral engine."""

import sys
from dataclasses import replace
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest

from generaldia.electronic_structure.determinant_frames import DeterminantFrame
from generaldia.electronic_structure.determinant_overlaps import (
    DeterminantColumnReader,
    determinant_overlap,
)


def embedded_frame(seed):
    # Four nonorthogonal orbitals in six dimensions. QR gives an independent
    # Cartesian representation of each orthonormal molecular orbital.
    rng = np.random.default_rng(seed)
    basis = rng.normal(size=(6, 4))
    orbitals, upper = np.linalg.qr(basis, mode="reduced")
    mol = SimpleNamespace(
        basis="embedded",
        charge=0,
        spin=0,
        nelec=(3, 3),
        atom_charges=lambda: (4, 1, 1),
        nao_nr=lambda: 4,
        embedding=basis,
        intor_symmetric=lambda _: basis.T @ basis,
    )
    weights = np.linalg.qr(rng.normal(size=(4, 2)))[0].T
    # Each pure closed shell is a singlet, as is any superposition of them.
    roots = np.stack([np.diag(w) for w in weights])
    frame = DeterminantFrame(
        np.arange(2.0), mol, np.linalg.inv(upper), roots, np.zeros(2), np.zeros(2)
    )
    # Expand into a common orthonormal determinant basis, independently of
    # the cross-integral contraction. Both spins use the same occupied set.
    occupations = list(combinations(range(4), 3))
    minors = np.array(
        [
            [np.linalg.det(orbitals[np.ix_(i, j)]) for j in occupations]
            for i in combinations(range(6), 3)
        ]
    )
    vectors = np.stack([((minors * w) @ minors.T).ravel() for w in weights])
    return frame, vectors


def test_six_electron_embedded_metric_and_column_order(monkeypatch):
    def integral(operator, left, right):
        assert operator == "int1e_ovlp"
        return left.embedding.T @ right.embedding

    engine = SimpleNamespace(intor_cross=integral)
    monkeypatch.setitem(sys.modules, "pyscf", SimpleNamespace(gto=engine))
    a, v = embedded_frame(321)
    b, w = embedded_frame(913)
    expected = v @ w.T
    assert not np.allclose(expected, expected.T)
    np.testing.assert_allclose(determinant_overlap(a, b), expected, atol=2e-14, rtol=0)
    reader = DeterminantColumnReader([a, b], 2)
    np.testing.assert_allclose(reader(0)[1], expected.T, atol=2e-14, rtol=0)
    np.testing.assert_allclose(reader(1)[0], expected, atol=2e-14, rtol=0)
    assert reader.pairs == 1
    engine.intor_cross = lambda *_: np.ones((3, 4))
    with pytest.raises(ValueError, match="cross-AO"):
        determinant_overlap(a, b)
    engine.intor_cross = lambda *_: 1.001 * a.mol.embedding.T @ a.mol.embedding
    with pytest.raises(ValueError, match="contractive orbital"):
        determinant_overlap(a, a)


def test_six_electron_metric_validation_precedes_integrals():
    a, _ = embedded_frame(123)
    with pytest.raises(ValueError, match="orthonormal molecular orbitals"):
        determinant_overlap(a, replace(a, mo=np.eye(4)))
    with pytest.raises(ValueError, match="orthonormal determinant states"):
        determinant_overlap(a, replace(a, roots=a.roots[[0, 0]]))
    with pytest.raises(ValueError, match="determinant dimensions"):
        determinant_overlap(a, replace(a, roots=a.roots[:, :3, :3]))
    with pytest.raises(ValueError, match="full molecular orbitals"):
        determinant_overlap(a, replace(a, mo=a.mo[:, :3]))
    with pytest.raises(ValueError, match="cover the requested states"):
        DeterminantColumnReader([a], 3)
    b, _ = embedded_frame(369)
    b.mol.basis = "different"
    with pytest.raises(ValueError, match="basis"):
        DeterminantColumnReader([a, b], 1)
    with pytest.raises(ValueError, match="basis"):
        determinant_overlap(a, b)
    b.mol.spin = 2
    with pytest.raises(ValueError, match="spin-zero"):
        determinant_overlap(a, b)
