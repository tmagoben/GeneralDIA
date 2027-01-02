"""Independent checks on degeneracy handling, energies and mixed-basis overlaps."""

import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from generaldia.electronic_structure.determinant_frames import determinant_frame
from generaldia.electronic_structure.determinant_overlaps import determinant_overlap

CHECKS = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/beh2_checks.py"))


def test_spin_resolution_with_rotated_singlet_triplet_tie_and_all_spin_sectors():
    e = np.array([-4, -3, -3, -2, -2, -1], dtype=float)
    s2 = np.diag([0.0, 2.0, 0.0, 0.0, 6.0, 12.0])
    v = np.eye(len(e))
    v[1:3, 1:3] = np.array([[1, -1], [1, 1]]) / np.sqrt(2)
    v[3:5, 3:5] = np.array([[0.6, 0.8], [-0.8, 0.6]])
    np.testing.assert_allclose(CHECKS["_singlets"](e, v, s2 @ v), [-4, -3, -2], atol=1e-14, rtol=0)


def test_refuse_spin_mixing_when_the_mean_spin_square_looks_physical():
    # An incomplete tie contains a mixture of singlet and quintet with <S²> = 2.
    v = np.sqrt([[2 / 3], [1 / 3]])
    sv = np.diag([0.0, 6.0]) @ v
    assert (v.T @ sv).item() == pytest.approx(2)
    with pytest.raises(RuntimeError, match="unresolved spin"):
        CHECKS["_singlets"](np.array([-3.0]), v, sv)


def test_refuse_unknown_spin_and_malformed_eigensystems():
    v = np.eye(2)
    e = np.array([-4.0, -3.0])
    with pytest.raises(RuntimeError, match="unresolved spin"):
        CHECKS["_singlets"](e, v, v * 3)
    for energy, roots, action in [
        (e[::-1], v, v),
        (e, v * 2, v),
        (e, v, v[:, 0]),
        (e, v, v * np.nan),
        (e[:1], v, v),
    ]:
        with pytest.raises(ValueError, match="invalid mixed-spin"):
            CHECKS["_singlets"](energy, roots, action)


@pytest.mark.optional
def test_seven_root_checks_at_linear_and_bent_geometries():
    pyscf = pytest.importorskip("pyscf")
    with pyscf.lib.with_omp_threads(1):
        frames = []
        for b in (0.0, 0.21):
            s, c = np.sin(b / 2), np.cos(b / 2)
            xyz = 1.33 * np.array([[0, 0, 0], [s, 0, -c], [s, 0, c]])
            f = determinant_frame([4, 1, 1], xyz, "sto-3g", charge=0, n_states=7)
            assert CHECKS["mixed_spin_check"](f) < 1e-9
            frames.append(f)

        left, right = frames
        cross = CHECKS["cross_check"]
        reference = cross(left, right)
        assert reference.shape == (7, 7)
        np.testing.assert_allclose(reference, determinant_overlap(left, right), rtol=0, atol=1e-11)
        np.testing.assert_allclose(cross(right, left), reference.T, rtol=0, atol=1e-11)
        # Rotating the degenerate 2-3 pair must act on rows of the block.
        u = np.eye(7)
        u[1:3, 1:3] = [[0.8, -0.6], [0.6, 0.8]]
        rotated = replace(left, roots=np.einsum("ij,jab->iab", u, left.roots))
        np.testing.assert_allclose(cross(rotated, right), u @ reference, rtol=0, atol=1e-11)
        with pytest.raises(ValueError, match="nonorthonormal"):
            cross(left, replace(right, roots=right.roots * 2))
        with pytest.raises(ValueError, match="ordered finite"):
            CHECKS["mixed_spin_check"](replace(left, energies=left.energies[::-1]))
