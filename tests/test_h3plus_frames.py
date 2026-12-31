"""Cross-geometry singlet-product overlaps against an independent FCI route."""

from dataclasses import replace

import numpy as np
import pytest

from generaldia.electronic_structure.fci_dipoles import FCIDipoleBackend
from generaldia.electronic_structure.h3plus_band import ao_reference
from generaldia.electronic_structure.h3plus_ci import ATOMIC_NUMBERS, h3plus_triangle
from generaldia.electronic_structure.h3plus_frames import frame_overlap, singlet_frame
from generaldia.h3plus_mixing import dipole_weighted_overlap


@pytest.fixture
def pyscf_threads():
    pyscf = pytest.importorskip("pyscf")
    previous = pyscf.lib.num_threads()
    try:
        pyscf.lib.num_threads(1)
        yield pyscf
    finally:
        pyscf.lib.num_threads(previous)


def test_invalid_inputs_rejected_before_solver():
    xyz = h3plus_triangle()
    with pytest.raises(ValueError, match="sto-3g"):
        singlet_frame(xyz, "unsupported")
    for invalid in (xyz[:2], xyz.astype(complex), np.full_like(xyz, np.nan), xyz[[1, 1, 0]]):
        with pytest.raises(ValueError, match="proton"):
            singlet_frame(invalid, "sto-3g")
    with pytest.raises(TypeError, match="SingletFrame"):
        frame_overlap(xyz, xyz)


@pytest.mark.optional
@pytest.mark.parametrize(("basis", "size"), [("sto-3g", 6), ("6-31g", 21)])
def test_full_frames_reproduce_fci_projected_links(pyscf_threads, basis, size):
    xyz = np.stack(
        [h3plus_triangle(0.875, x, y) for x, y in ((0, 0), (0.035, 0.012), (-0.018, 0.049))]
    )
    frames = [singlet_frame(p, basis) for p in xyz]
    energies, dipoles = ao_reference(xyz[1], basis)
    np.testing.assert_allclose(frames[1].energies, energies, atol=1e-12, rtol=0)
    np.testing.assert_allclose(frames[1].dipoles, dipoles, atol=1e-12, rtol=0)
    backend = FCIDipoleBackend(basis=basis, n_states=4, charge=1, conv_tol=1e-11, max_orbitals=8)
    loop = backend.calculate_loop(ATOMIC_NUMBERS, xyz, path_id="check-dense")
    for i, left in enumerate(frames):
        j = (i + 1) % len(frames)
        right = frames[j]
        np.testing.assert_allclose(frame_overlap(left, left), np.eye(size), atol=2e-11, rtol=0)
        s = frame_overlap(left, right)
        assert s.dtype == np.float64 and s.shape == (size, size)
        np.testing.assert_allclose(s, frame_overlap(right, left).T, atol=2e-11, rtol=0)
        ref = loop.cyclic_overlaps[i, :3, :3].numpy()
        mu = loop.path[j].dipole_matrix_elements[:, 0, 1:3]
        # Gauge-invariant comparisons, including a link into an exact doublet.
        np.testing.assert_allclose(left.energies[:4], loop.path[i].energies, atol=1e-8, rtol=0)
        np.testing.assert_allclose(abs(s[0, 0]), abs(ref[0, 0]), atol=1e-8, rtol=0)
        np.testing.assert_allclose(
            np.linalg.norm(s[0, 1:3]), np.linalg.norm(ref[0, 1:]), atol=1e-7, rtol=0
        )
        np.testing.assert_allclose(
            np.linalg.svd(s[1:3, 1:3], compute_uv=False),
            np.linalg.svd(ref[1:, 1:], compute_uv=False),
            atol=1e-7,
            rtol=0,
        )
        measured = right.dipoles[:, 0, 1:3] @ s[0, 1:3] / s[0, 0]
        np.testing.assert_allclose(measured, dipole_weighted_overlap(ref, mu), atol=1e-7, rtol=0)


@pytest.mark.optional
def test_rectangular_frames_and_invalid_cross_integrals(pyscf_threads, monkeypatch):
    left = singlet_frame(h3plus_triangle(), "sto-3g")
    right = singlet_frame(h3plus_triangle(0.88, 0.01, 0.025), "6-31g")
    s = frame_overlap(left, right)
    assert s.shape == (6, 21)
    np.testing.assert_allclose(s, frame_overlap(right, left).T, atol=2e-11, rtol=0)
    with pytest.raises(ValueError, match="contraction"):
        frame_overlap(left, replace(left, coefficients=2 * left.coefficients))
    monkeypatch.setattr(pyscf_threads.gto, "intor_cross", lambda *_: np.full((3, 6), np.nan))
    with pytest.raises(ValueError, match="cross-AO"):
        frame_overlap(left, right)
