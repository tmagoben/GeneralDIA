"""Training Gram matrix against separate physical two-geometry calculations."""

from dataclasses import replace

import numpy as np
import pytest

from generaldia.electronic_structure.h3plus_ci import h3plus_triangle
from generaldia.electronic_structure.h3plus_frames import frame_overlap, singlet_frame
from generaldia.electronic_structure.h3plus_gram import singlet_gram


@pytest.fixture
def pyscf_threads():
    pyscf = pytest.importorskip("pyscf")
    previous = pyscf.lib.num_threads()
    try:
        pyscf.lib.num_threads(1)
        yield pyscf
    finally:
        pyscf.lib.num_threads(previous)


def test_invalid_gram_inputs_before_optional_import():
    with pytest.raises(ValueError):
        singlet_gram([])
    for invalid in (0, -1, 3.0, True):
        with pytest.raises(ValueError):
            singlet_gram([None], invalid)
    with pytest.raises(TypeError, match="SingletFrame"):
        singlet_gram([None])


@pytest.mark.optional
@pytest.mark.parametrize("basis", ["sto-3g", "6-31g"])
def test_training_gram_matches_all_individual_blocks(pyscf_threads, basis):
    frames = [
        singlet_frame(h3plus_triangle(*args), basis)
        for args in ((0.85, 0, 0), (0.90, 0.02, 0.05), (0.875, -0.08, 0.018))
    ]
    # A repeated geometry with a different sign must keep its cross-frame signs.
    frames.append(replace(frames[0], coefficients=-frames[0].coefficients))
    reference = np.array([[frame_overlap(a, b) for b in frames] for a in frames])
    n = len(frames)
    full = singlet_gram(frames, len(frames[0].energies))
    np.testing.assert_allclose(full, reference, atol=2e-11, rtol=0)
    for k, gram in ((3, singlet_gram(frames, 3)), (6, singlet_gram(frames))):
        assert gram.shape == (n, n, k, k) and gram.dtype == np.float64
        np.testing.assert_allclose(gram, full[:, :, :k, :k], atol=2e-12, rtol=0)
        for i in range(n):
            np.testing.assert_allclose(gram[i, i], np.eye(k), atol=2e-12, rtol=0)
        np.testing.assert_allclose(gram[0, -1], -np.eye(k), atol=2e-12, rtol=0)
        matrix = gram.transpose(0, 2, 1, 3).reshape(n * k, n * k)
        np.testing.assert_allclose(matrix, matrix.T, atol=2e-12, rtol=0)
        assert np.linalg.eigvalsh(matrix).min() >= -2e-12


@pytest.mark.optional
def test_invalid_physical_gram_data(pyscf_threads, monkeypatch):
    frame = singlet_frame(h3plus_triangle(), "sto-3g")
    other = singlet_frame(h3plus_triangle(), "6-31g")
    with pytest.raises(ValueError, match="basis"):
        singlet_gram([frame, other])
    with pytest.raises(ValueError, match="requested"):
        singlet_gram([frame], 7)
    c = frame.coefficients
    for bad in (c.astype(complex), np.full_like(c, np.nan), c[1:], c[:, :-1]):
        with pytest.raises(ValueError, match="coefficients"):
            singlet_gram([replace(frame, coefficients=bad)])
    with pytest.raises(ValueError, match="orthonormal"):
        singlet_gram([replace(frame, coefficients=0.5 * c)])
    monkeypatch.setattr(frame.mol, "intor_symmetric", lambda name: np.array([[np.nan]]))
    with pytest.raises(ValueError, match="AO overlaps"):
        singlet_gram([frame])
