"""Physical determinant contractions, frame gauges and sparse pair accounting."""

from dataclasses import replace
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest

from generaldia.electronic_structure import determinant_overlaps
from generaldia.electronic_structure.determinant_frames import determinant_frame
from generaldia.electronic_structure.determinant_overlaps import (
    DeterminantColumnReader,
    _exterior,
    determinant_overlap,
)


def test_exterior_uses_bitstring_order_and_fermionic_sign():
    rng = np.random.default_rng(19)
    s = rng.normal(size=(6, 6))
    indices = sorted(combinations(range(len(s)), 2), key=lambda x: sum(1 << j for j in x))
    expected = [[np.linalg.det(s[np.ix_(a, b)]) for b in indices] for a in indices]
    np.testing.assert_allclose(_exterior(s, 2), expected, rtol=1e-13, atol=1e-14)
    np.testing.assert_array_equal(_exterior(s, 1), s)


def test_invalid_requests_before_import():
    with pytest.raises(ValueError):
        DeterminantColumnReader([], 2)
    for k in (0, True, 1.0, -1):
        with pytest.raises(ValueError):
            DeterminantColumnReader([None], k)
    with pytest.raises(TypeError, match="DeterminantFrame"):
        DeterminantColumnReader([None], 1)


def test_pair_validation_and_partial_column_retry(monkeypatch):
    # Simulate an integral failure after the first successful pair.
    frames = [SimpleNamespace(index=i, energies=np.arange(2)) for i in range(4)]
    calls = []

    def read(left, right, k):
        calls.append((left.index, right.index))
        if len(calls) == 2:
            raise RuntimeError("integral failure")
        return np.eye(k)

    monkeypatch.setattr(determinant_overlaps, "_identity", lambda f: (1,))
    monkeypatch.setattr(determinant_overlaps, "_block", read)
    reader = DeterminantColumnReader(frames, 2)
    for bad in (True, 0.0, -1, 4):
        for i, j in ((bad, 0), (0, bad), (bad, bad)):
            with pytest.raises(ValueError, match="index"):
                reader.pair(i, j)
    np.testing.assert_array_equal(reader.pair(2, 2), np.eye(2))
    assert not calls and reader.pairs == 0 and not reader.indices
    with pytest.raises(RuntimeError, match="integral failure"):
        reader(3)
    assert not reader.indices and reader.pairs == 1
    reader.pair(3, 0)
    reader.pair(3, 1)
    assert not reader.indices and reader.pairs == 2
    reader(3)
    assert calls == [(0, 3), (1, 3), (3, 1), (2, 3)]
    assert reader.indices == (3,) and reader.pairs == 3


@pytest.fixture
def pyscf():
    package = pytest.importorskip("pyscf")
    old = package.lib.num_threads()
    try:
        package.lib.num_threads(1)
        yield package
    finally:
        package.lib.num_threads(old)


def frame(r, numbers=(3, 1), basis="sto-3g", k=4):
    return determinant_frame(numbers, [[0, 0, -r / 2], [0, 0, r / 2]], basis, charge=0, n_states=k)


@pytest.mark.optional
@pytest.mark.parametrize(
    ("numbers", "basis", "k", "r"),
    [((1, 1), "sto-3g", 2, 0.74), ((3, 1), "sto-3g", 4, 1.55), ((3, 1), "6-31g", 4, 1.55)],
)
def test_match_pyscf_and_rotated_states(pyscf, numbers, basis, k, r):
    left, right = (frame(b, numbers, basis, k) for b in (r, r + 0.1))
    orbital = left.mo.T @ pyscf.gto.intor_cross("int1e_ovlp", left.mol, right.mol) @ right.mo
    expected = np.array(
        [
            [
                pyscf.fci.addons.overlap(bra, ket, len(orbital), left.mol.nelec, s=orbital)
                for ket in right.roots
            ]
            for bra in left.roots
        ]
    )
    np.testing.assert_allclose(determinant_overlap(left, right), expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(determinant_overlap(right, left), expected.T, atol=1e-12, rtol=0)
    np.testing.assert_allclose(determinant_overlap(left, left), np.eye(k), atol=1e-10, rtol=0)
    q = np.eye(k)
    q[0, 0] = -1
    if k == 4:
        assert abs(left.energies[2] - left.energies[3]) < 1e-8
        q[2:, 2:] = [[0.6, -0.8], [0.8, 0.6]]
    rotated = replace(left, roots=np.einsum("ij,jab->iab", q, left.roots))
    np.testing.assert_allclose(
        determinant_overlap(rotated, right), q @ expected, atol=1e-12, rtol=0
    )


@pytest.mark.optional
def test_reader_reuses_transposes_and_retries_failed_column(pyscf, monkeypatch):
    frames = [frame(b) for b in (1.5, 1.6, 1.7, 1.8)]
    columns = np.array([[determinant_overlap(f, g)[:2, :2] for g in frames] for f in frames])
    keys = {id(f.mol): i for i, f in enumerate(frames)}
    cross = pyscf.gto.intor_cross
    measured = []

    def tracked(name, a, b):
        measured.append(tuple(sorted((keys[id(a)], keys[id(b)]))))
        return cross(name, a, b)

    monkeypatch.setattr(pyscf.gto, "intor_cross", tracked)
    reader = DeterminantColumnReader(frames, 2)
    assert not measured and not reader.indices and not reader.pairs
    for bad in (False, 0.0, -1, len(frames)):
        with pytest.raises(ValueError, match="index"):
            reader(bad)
    for i in (2, 2, 1, 3, 0):
        col = reader(i)
        np.testing.assert_allclose(col, columns[:, i], atol=1e-12, rtol=0)
        col[:] = np.nan
        assert len(measured) == reader.pairs == len(set(measured))
        if i == 2:
            with monkeypatch.context() as patch:
                patch.setattr(pyscf.gto, "intor_cross", lambda *args: np.eye(6) * 1e4)
                with pytest.raises(ValueError, match="contractive"):
                    reader(1)
                assert reader.indices == (2,) and reader.pairs == 3
    assert reader.indices == (2, 1, 3, 0) and reader.pairs == 6


@pytest.mark.optional
def test_permuted_edges_and_columns_share_unordered_blocks(pyscf, monkeypatch):
    frames = [frame(r) for r in (1.8, 1.6, 1.5, 1.7, 1.4)]
    ref = np.array([[determinant_overlap(a, b) for b in frames] for a in frames])
    keys = {id(f.mol): i for i, f in enumerate(frames)}
    cross = pyscf.gto.intor_cross
    measured = set()

    def tracked(name, a, b):
        key = tuple(sorted((keys[id(a)], keys[id(b)])))
        assert a is not b and key not in measured
        measured.add(key)
        return cross(name, a, b)

    monkeypatch.setattr(pyscf.gto, "intor_cross", tracked)
    reader = DeterminantColumnReader(frames, 4)
    for i, j in [(4, 0), (3, 2), (0, 4), (3, 1)]:
        block = reader.pair(i, j)
        np.testing.assert_allclose(block, ref[i, j], atol=1e-12, rtol=0)
        block.fill(np.nan)
        np.testing.assert_allclose(reader.pair(j, i), ref[j, i], atol=1e-12, rtol=0)
    assert reader.pairs == len(measured) == 3 and not reader.indices
    for index, expected in ((3, 5), (0, 7), (3, 7), (4, 9), (1, 10), (2, 10)):
        column = reader(index)
        np.testing.assert_allclose(column, ref[:, index], atol=1e-12, rtol=0)
        column.fill(np.nan)
        for i in range(len(frames)):
            np.testing.assert_allclose(reader.pair(index, i), ref[index, i], atol=1e-12, rtol=0)
        assert reader.pairs == len(measured) == expected
    assert reader.indices == (3, 0, 4, 1, 2)


@pytest.mark.optional
def test_reject_inconsistent_frames(pyscf, monkeypatch):
    a = frame(1.6)
    for b in (frame(1.6, numbers=(1, 3)), frame(1.6, basis="6-31g")):
        with pytest.raises(ValueError, match="atom order, charge and basis"):
            determinant_overlap(a, b)
        with pytest.raises(ValueError, match="atom order, charge and basis"):
            DeterminantColumnReader([a, b], 2)
    with pytest.raises(ValueError, match="requested states"):
        DeterminantColumnReader([a], 5)
    for bad in (
        replace(a, mo=a.mo[:-1]),
        replace(a, roots=a.roots[:-1]),
        replace(a, mo=a.mo * 0.9),
        replace(a, roots=a.roots * 0.9),
        replace(a, roots=a.roots.astype(complex)),
        replace(a, mo=a.mo * np.nan),
    ):
        with pytest.raises(ValueError):
            determinant_overlap(a, bad)
    monkeypatch.setattr(pyscf.gto, "intor_cross", lambda *args: np.eye(5))
    with pytest.raises(ValueError, match="cross-AO dimensions"):
        determinant_overlap(a, a)
