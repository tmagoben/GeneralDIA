"""Test singlet overlaps in a common Euclidean space without an integral engine."""

import sys
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pytest

from generaldia.electronic_structure.h3plus_frames import SingletFrame
from generaldia.electronic_structure.h3plus_gram import (
    SingletColumnReader,
    singlet_columns,
    singlet_gram,
)


@dataclass
class Orbitals:
    """Columns are AO vectors, so mixed integrals are just dot products."""

    vectors: np.ndarray
    basis: str = "sto-3g"
    spin: int = 0
    charge: int = 0

    def atom_charges(self):
        return (1, 1)

    def nao_nr(self):
        return self.vectors.shape[1]

    def intor_symmetric(self, name):
        assert name == "int1e_ovlp"
        return self.vectors.T @ self.vectors


@pytest.fixture
def system(monkeypatch):
    def concatenate(a, b):
        return Orbitals(np.column_stack([a.vectors, b.vectors]))

    def mixed(name, a, b):
        assert name == "int1e_ovlp"
        return a.vectors.T @ b.vectors

    gto = SimpleNamespace(conc_mol=concatenate, intor_cross=mixed)
    monkeypatch.setitem(sys.modules, "pyscf", SimpleNamespace(gto=gto))

    rng = np.random.default_rng(765)
    frames, exact = [], []
    for _ in range(5):
        # Start with orthonormal orbitals in R^4, then shear the local AO basis.
        q = np.linalg.qr(rng.normal(size=(4, 2)))[0]
        u, v = q.T
        products = np.column_stack(
            [np.kron(u, u), (np.kron(u, v) + np.kron(v, u)) / np.sqrt(2), np.kron(v, v)]
        )
        states = products @ np.linalg.qr(rng.normal(size=(3, 3)))[0]
        exact.append(states)
        ao = q @ np.array([[1.0, 0.6], [0.0, 0.8]])
        c = np.linalg.lstsq(np.kron(ao, ao), states, rcond=None)[0]
        frames.append(SingletFrame(np.arange(3.0), np.zeros((3, 3, 3)), Orbitals(ao), c))

    # Direct inner products of the original 16-dimensional wavefunctions.
    expected = np.array([[a.T @ b for b in exact] for a in exact])
    return frames, expected, gto


@pytest.mark.parametrize("k", [1, 2, 3])
def test_dense_and_sparse_overlaps_in_nonorthogonal_bases(system, k):
    frames, exact, _ = system
    ref = exact[:, :, :k, :k]
    np.testing.assert_allclose(singlet_gram(frames, k), ref, atol=1e-13, rtol=0)
    for ids in ([3], [4, 1], [2, 3, 4, 1, 0]):
        np.testing.assert_allclose(singlet_columns(frames, ids, k), ref[:, ids], atol=1e-13, rtol=0)


def test_incremental_columns_preserve_gauge_and_pair_counts(system):
    frames, exact, _ = system
    read = SingletColumnReader(frames, 3)
    for j, pairs in zip((3, 1, 3, 4, 2, 0), (4, 7, 7, 9, 10, 10), strict=True):
        column = read(j)
        np.testing.assert_allclose(column, exact[:, j], atol=1e-13, rtol=0)
        assert read.pairs == pairs
        column[:] = np.nan
    assert read.indices == (3, 1, 4, 2, 0)


def test_invalid_overlap_does_not_enter_cache(system, monkeypatch):
    frames, exact, gto = system
    read = SingletColumnReader(frames, 2)
    read(1)
    for invalid, message in [
        (np.full((6, 2), np.nan), "finite real"),
        (np.full((6, 2), 2.0), "contractive"),
    ]:
        with monkeypatch.context() as patch:
            patch.setattr(gto, "intor_cross", lambda *_args, result=invalid: result)
            with pytest.raises(ValueError, match=message):
                read(2)
        assert read.indices == (1,) and read.pairs == 4
    np.testing.assert_allclose(read(2), exact[:, 2, :2, :2], atol=1e-13, rtol=0)


def test_incompatible_or_unnormalized_frames(system):
    frames, _, _ = system
    f = frames[0]
    with pytest.raises(ValueError, match="basis"):
        singlet_gram([f, replace(f, mol=replace(f.mol, basis="6-31g"))], 3)
    with pytest.raises(ValueError, match="requested"):
        singlet_gram(frames, 4)
    invalid = replace(f, coefficients=f.coefficients * 0.95)
    with pytest.raises(ValueError, match="orthonormal"):
        singlet_gram([invalid], 3)
    read = SingletColumnReader([invalid], 3)
    with pytest.raises(ValueError, match="index"):
        read(True)
    with pytest.raises(ValueError, match="orthonormal"):
        read(0)
    assert read.indices == ()
