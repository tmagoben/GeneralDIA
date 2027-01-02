"""Diatomic two-electron frames and safeguards against mixing molecules."""

from dataclasses import replace

import numpy as np
import pytest

from generaldia.electronic_structure.fci_dipoles import FCIDipoleBackend
from generaldia.electronic_structure.h3plus_frames import frame_overlap, two_electron_frame
from generaldia.electronic_structure.h3plus_gram import (
    SingletColumnReader,
    singlet_columns,
    singlet_gram,
)


@pytest.fixture
def pyscf_threads():
    pyscf = pytest.importorskip("pyscf")
    previous = pyscf.lib.num_threads()
    try:
        pyscf.lib.num_threads(1)
        yield
    finally:
        pyscf.lib.num_threads(previous)


def test_invalid_inputs_rejected_before_optional_import():
    xyz = np.array([[-0.3, 0, 0], [0.5, 0, 0]])
    for numbers in ([1], [[1, 1]], [0, 2], [1.5, 0.5], [True, True], [1, np.nan]):
        with pytest.raises(ValueError, match="atomic"):
            two_electron_frame(numbers, xyz, "sto-3g", charge=0)
    for charge in (True, 1.0, 0, 2, -1):
        with pytest.raises(ValueError, match="charge"):
            two_electron_frame([2, 1], xyz, "sto-3g", charge=charge)
    for bad in (xyz[:1], xyz.astype(complex), xyz[[1, 1]], xyz * np.nan):
        with pytest.raises(ValueError, match=r"coordinates|distinct"):
            two_electron_frame([2, 1], bad, "sto-3g", charge=1)
    with pytest.raises(ValueError, match="sto-3g"):
        two_electron_frame([1, 1], xyz, "other", charge=0)


@pytest.mark.optional
@pytest.mark.parametrize(("numbers", "charge"), [((1, 1), 0), ((2, 1), 1)])
@pytest.mark.parametrize(("basis", "size"), [("sto-3g", 3), ("6-31g", 10)])
def test_diatomic_frames_match_fci_and_sparse_columns(pyscf_threads, numbers, charge, basis, size):
    # Off-center bonds expose missing nuclear terms in permanent dipole comparisons.
    xyz = np.array([[[-0.3, 0, 0], [0.5, 0, 0]], [[-0.34, 0.1, 0], [0.525, 0, 0.04]]])
    frames = [two_electron_frame(numbers, point, basis, charge=charge) for point in xyz]
    backend = FCIDipoleBackend(basis=basis, charge=charge, n_states=3, conv_tol=1e-11)
    path = backend.calculate_path(numbers, xyz, path_id="diatomic")
    for i, frame in enumerate(frames):
        assert frame.energies.shape == (size,)
        np.testing.assert_allclose(frame.energies[:3], path[i].energies, atol=1e-8, rtol=0)
        nuclear = np.einsum("a,ax->x", numbers, frame.mol.atom_coords())
        total = frame.dipoles[:, :3, :3] + nuclear[:, None, None] * np.eye(3)
        reference = path[i].dipole_matrix_elements.numpy()
        # State signs are independent, while permanent dipoles retain their sign.
        np.testing.assert_allclose(
            total.diagonal(axis1=1, axis2=2),
            reference.diagonal(axis1=1, axis2=2),
            atol=1e-7,
            rtol=0,
        )
        np.testing.assert_allclose(abs(total), abs(reference), atol=1e-7, rtol=0)

    overlap = frame_overlap(*frames)
    np.testing.assert_allclose(
        abs(overlap[:3, :3]), abs(path.adjacent_overlaps[0].numpy()), atol=1e-7, rtol=0
    )
    gram = singlet_gram(frames, n_states=size)
    np.testing.assert_allclose(gram[0, 1], overlap, atol=1e-11, rtol=0)
    column = singlet_columns(frames, [1], n_states=size)
    reader = SingletColumnReader(frames, n_states=size)
    np.testing.assert_allclose(column[:, 0], gram[:, 1], atol=1e-11, rtol=0)
    np.testing.assert_allclose(reader(1), gram[:, 1], atol=1e-11, rtol=0)
    np.testing.assert_allclose(reader(0), gram[:, 0], atol=1e-11, rtol=0)
    assert reader.pairs == 1


@pytest.mark.optional
def test_incompatible_same_size_frames_rejected(pyscf_threads):
    xyz = np.array([[-0.3, 0, 0], [0.5, 0, 0]])
    frame = two_electron_frame([2, 1], xyz, "sto-3g", charge=1)
    for other in (
        two_electron_frame([1, 1], xyz, "sto-3g", charge=0),
        two_electron_frame([1, 2], xyz[::-1], "sto-3g", charge=1),
    ):
        pair = [frame, other]
        with pytest.raises(ValueError, match="atom order"):
            frame_overlap(*pair)
        with pytest.raises(ValueError, match="atom order"):
            singlet_gram(pair, 3)
        with pytest.raises(ValueError, match="atom order"):
            singlet_columns(pair, [0], 3)
        with pytest.raises(ValueError, match="atom order"):
            SingletColumnReader(pair, 3)
    with pytest.raises(ValueError, match="coefficients"):
        frame_overlap(frame, replace(frame, coefficients=frame.coefficients[1:]))
    with pytest.raises(ValueError, match="atomic orbitals"):
        two_electron_frame([1] * 5, np.arange(15).reshape(5, 3), "6-31g", charge=3)
