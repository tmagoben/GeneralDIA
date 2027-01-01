"""Independent geometry and physical-vector checks on the new transport loops."""

import runpy
from pathlib import Path

import numpy as np
import pytest

from generaldia.electronic_structure.fci_dipoles import FCIDipoleBackend
from generaldia.electronic_structure.h3plus_frames import frame_overlap, singlet_frame

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
DEV11 = runpy.run_path(str(EXAMPLES / "21_h3plus_manifold.py"))
DRIVER = runpy.run_path(str(EXAMPLES / "22_h3plus_transport.py"))


def bonds(xyz):
    return np.linalg.norm(xyz[:, [0, 0, 1]] - xyz[:, [1, 2, 2]], axis=-1)


def test_new_loops_vary_mean_bond_and_have_expected_winding_without_leakage():
    train, previous = DEV11["split_geometries"]()
    paths = DRIVER["new_paths"]()
    assert len(paths) == 4 and sum(name.startswith("displaced") for name in paths) == 2
    # Sorting removes the proton label dependence before checking for duplicates.
    used = {
        tuple(row)
        for row in np.sort(bonds(np.concatenate([train, *previous.values()])), axis=1).round(9)
    }
    for name, xyz in paths.items():
        assert xyz.shape == (24, 3, 3) and np.isfinite(xyz).all()
        lengths = bonds(xyz)
        assert np.ptp(lengths.mean(axis=1)) > 1e-9
        shapes = {tuple(row) for row in np.sort(lengths, axis=1).round(9)}
        assert len(shapes) == 24 and shapes.isdisjoint(used)
        used.update(shapes)

        # Project onto the two distortion modes. Include the final edge back to point zero.
        a, b, c = lengths.T
        z = (2 * a - b - c) / np.sqrt(6) + 1j * (b - c) / np.sqrt(2)
        assert np.min(np.abs(z)) > 1e-9
        winding = np.angle(np.roll(z, -1) * z.conj()).sum() / (2 * np.pi)
        assert abs(winding) == pytest.approx(0 if name.startswith("displaced") else 1)


@pytest.mark.optional
@pytest.mark.parametrize("basis", ["sto-3g", "6-31g"])
def test_new_enclosing_loop_matches_determinant_fci_in_both_directions(basis):
    pyscf = pytest.importorskip("pyscf")
    name, xyz = next(
        (n, x) for n, x in DRIVER["new_paths"]().items() if not n.startswith("displaced")
    )
    previous = pyscf.lib.num_threads()
    try:
        pyscf.lib.num_threads(1)
        backend = FCIDipoleBackend(
            basis=basis, n_states=4, charge=1, conv_tol=1e-11, max_orbitals=8
        )
        target = DEV11["DEV10"]["physical_loop"](backend, xyz, name)[-1]
        frames = [singlet_frame(p, basis) for p in xyz]
        overlaps = np.stack(
            [frame_overlap(f, frames[(i + 1) % len(frames)])[:3, :3] for i, f in enumerate(frames)]
        )
    finally:
        pyscf.lib.num_threads(previous)
    dipoles = np.stack([f.dipoles[:, 0, 1:3] for f in frames])
    vectors = DEV11["directed_vectors"](overlaps, dipoles)
    assert vectors.shape == target.shape == (2, 24, 3)
    np.testing.assert_allclose(vectors, target, atol=1e-7, rtol=0)
