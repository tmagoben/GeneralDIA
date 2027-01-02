"""Spot checks for the mixed-spin and orbital-transformation LiH references."""

import runpy
from pathlib import Path

import numpy as np
import pytest

from generaldia.electronic_structure.determinant_frames import determinant_frame
from generaldia.electronic_structure.determinant_overlaps import determinant_overlap

D = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/lih_checks.py"))


def test_identify_singlets_without_assuming_fixed_spin_order():
    energy = np.arange(12.0)
    ss = np.array([0, 2, 0, 2, 2, 0, 0, 6, 0, 2, 2, 0], dtype=float)
    select = D["_five_singlets"]
    np.testing.assert_array_equal(select(energy[::-1], ss[::-1]), [0, 2, 5, 6, 8])
    with pytest.raises(ValueError, match="fewer"):
        select(energy, np.full(12, 2))
    with pytest.raises(ValueError, match="twelve"):
        select(energy[:10], ss[:10])
    for unexpected in (np.nan, 1e-6, 0.5):
        ss[0] = unexpected
        with pytest.raises(ValueError, match="unresolved spin"):
            select(energy, ss)


@pytest.mark.optional
@pytest.mark.parametrize("basis", ("sto-3g", "6-31g"))
def test_same_basis_independent_reference_algorithms(basis):
    pyscf = pytest.importorskip("pyscf")
    with pyscf.lib.with_omp_threads(1):
        frames = []
        for length in (1.35, 1.60, 1.85):
            xyz = [[0, 0, -length / 2], [0, 0, length / 2]]
            f = determinant_frame((3, 1), xyz, basis, charge=0, n_states=5)
            assert D["spin_check"](f) < 1e-9
            frames.append(f)
        a, b = frames[0], frames[-1]
        actual = D["cross_check"](a, b)
        np.testing.assert_allclose(actual, determinant_overlap(a, b)[:4, :4], atol=1e-11, rtol=0)
        np.testing.assert_allclose(actual.T, D["cross_check"](b, a), atol=1e-11, rtol=0)
        with pytest.raises(ValueError, match="enough roots"):
            D["cross_check"](a, b, k=6)
