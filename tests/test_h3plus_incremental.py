"""Check incremental H3+ acquisition against physical AO calls and signed frames."""

from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest

from generaldia.electronic_structure import h3plus_gram as gram
from generaldia.electronic_structure.h3plus_ci import h3plus_triangle
from generaldia.electronic_structure.h3plus_frames import frame_overlap, singlet_frame
from generaldia.electronic_structure.h3plus_gram import SingletColumnReader


def test_reader_rejects_invalid_arguments_before_backend_access():
    with pytest.raises(ValueError):
        SingletColumnReader([])
    for k in (True, 3.0, -1, 0):
        with pytest.raises(ValueError):
            SingletColumnReader([None], k)
    with pytest.raises(TypeError, match="SingletFrame"):
        SingletColumnReader([None])


@pytest.fixture
def gto():
    pyscf = pytest.importorskip("pyscf")
    old = pyscf.lib.num_threads()
    try:
        pyscf.lib.num_threads(1)
        yield pyscf.gto
    finally:
        pyscf.lib.num_threads(old)


@pytest.mark.optional
@pytest.mark.parametrize(("basis", "k"), [("sto-3g", 3), ("6-31g", 6)])
def test_each_unordered_pair_measured_once_without_dense_gram(gto, monkeypatch, basis, k):
    frames = [
        singlet_frame(h3plus_triangle(*args), basis)
        for args in (
            (0.85, 0, 0),
            (0.9, 0.02, 0.05),
            (0.875, -0.08, 0.018),
            (0.89, 0.04, -0.021),
            (0.86, -0.03, 0),
        )
    ]
    frames[1] = replace(frames[1], coefficients=-frames[1].coefficients)
    expected = np.array([[frame_overlap(a, b)[:k, :k] for b in frames] for a in frames])
    coords = {tuple(f.mol.atom_coords().ravel()): i for i, f in enumerate(frames)}
    physical_cross = gto.intor_cross
    observed = []

    def tracked(name, left, right):
        assert name == "int1e_ovlp" and right.natm == 3
        j = coords[tuple(right.atom_coords().ravel())]
        for xyz in left.atom_coords().reshape(-1, 9):
            i = coords[tuple(xyz)]
            assert i != j
            observed.append(tuple(sorted((i, j))))
        return physical_cross(name, left, right)

    def forbidden(*args):
        raise AssertionError("incremental reads cannot build a training Gram matrix")

    monkeypatch.setattr(gto, "intor_cross", tracked)
    monkeypatch.setattr(gram, "singlet_gram", forbidden)
    reader = SingletColumnReader(frames, k)
    assert reader.indices == () and reader.pairs == 0 and not observed
    acquired = {}
    for j in (3, 0, 3, 1, 4, 2, 4):
        col = reader(j)
        assert col.shape == (len(frames), k, k) and col.dtype == np.float64
        np.testing.assert_allclose(col, expected[:, j], rtol=0, atol=2e-12)
        for i, earlier in acquired.items():
            np.testing.assert_array_equal(col[i], earlier[j].T)
        acquired[j] = col.copy()
        col[:] = np.nan  # Mutating caller-owned arrays must never corrupt future reads.
        pairs = {p for p in combinations(range(len(frames)), 2) if set(p) & acquired.keys()}
        assert reader.indices == tuple(acquired)
        assert len(observed) == reader.pairs == len(pairs)
        assert set(observed) == pairs


@pytest.mark.optional
def test_invalid_frames_and_indices_do_not_acquire_pairs(gto, monkeypatch):
    f = singlet_frame(h3plus_triangle(), "sto-3g")
    other = singlet_frame(h3plus_triangle(), "6-31g")
    with pytest.raises(ValueError, match="basis"):
        SingletColumnReader([f, other])
    with pytest.raises(ValueError, match="requested"):
        SingletColumnReader([f], 7)
    for c in (f.coefficients[:, :-1], f.coefficients.astype(complex), np.nan * f.coefficients):
        with pytest.raises(ValueError, match="coefficients"):
            SingletColumnReader([replace(f, coefficients=c)])
    reader = SingletColumnReader([f])
    for bad in (False, 0.0, -1, 1, None):
        with pytest.raises(ValueError, match="index"):
            reader(bad)
    assert reader.indices == () and reader.pairs == 0
    np.testing.assert_array_equal(reader(0), np.eye(6)[None])
    assert reader.indices == (0,) and reader.pairs == 0
    with pytest.raises(ValueError, match="orthonormal"):
        SingletColumnReader([replace(f, coefficients=f.coefficients * 0.9)])(0)
    monkeypatch.setattr(f.mol, "intor_symmetric", lambda name: np.full((3, 3), np.nan))
    with pytest.raises(ValueError, match="finite real"):
        SingletColumnReader([f])(0)


@pytest.mark.optional
def test_failed_read_leaves_previous_cache_intact(gto, monkeypatch):
    frames = [singlet_frame(h3plus_triangle(bond), "sto-3g") for bond in (0.85, 0.875, 0.9)]
    reader = SingletColumnReader(frames)
    first = reader(1)
    for value, reason in ((np.nan, "finite real"), (1e3, "contractive")):
        with monkeypatch.context() as patch:
            patch.setattr(gto, "intor_cross", lambda *args, x=value: np.full((3, 3), x))
            with pytest.raises(ValueError, match=reason):
                reader(0)
            assert reader.indices == (1,) and reader.pairs == 2
            np.testing.assert_array_equal(first, reader(1))
    np.testing.assert_array_equal(reader(0)[1], first[0].T)
    assert reader.indices == (1, 0) and reader.pairs == 3
