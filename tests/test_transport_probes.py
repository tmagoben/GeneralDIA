"""Check the dev16 sources, velocities, signed steps and split without electronic data."""

import runpy
from pathlib import Path

import numpy as np
import pytest

D = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/transport_probes.py"))


@pytest.mark.parametrize("name,atoms,n", [("H3+", 3, 219), ("H2", 2, 41), ("HeH+", 2, 41)])
def test_labeled_bond_path_and_cartesian_velocity(name, atoms, n):
    train, source, velocity, targets = D["split"](name)
    assert train.shape == (n, atoms, 3)
    assert source.shape == velocity.shape == (12, atoms, 3)
    assert targets.shape == (3, 2, 12, atoms, 3)
    assert D["STEPS"] == (0.012, 0.006, 0.003)
    i, j = np.triu_indices(atoms, 1)
    edges = source[:, i] - source[:, j]
    lengths = np.linalg.norm(edges, axis=-1)
    rates = np.sum(edges * (velocity[:, i] - velocity[:, j]), axis=-1) / lengths
    np.testing.assert_allclose(np.linalg.norm(rates, axis=-1), 1, atol=1e-13, rtol=0)
    steps = np.outer(D["STEPS"], [-1, 1])
    actual = np.linalg.norm(targets[..., i, :] - targets[..., j, :], axis=-1)
    np.testing.assert_allclose(actual, lengths + steps[..., None, None] * rates, atol=1e-13, rtol=0)

    if atoms == 2:
        b = {"H2": 0.74, "HeH+": 0.80}[name]
        np.testing.assert_allclose(train[:, 1, 2] * 2, np.linspace(b - 0.15, b + 0.15, 41))
        np.testing.assert_allclose(source[:, 1, 2] * 2, b + (np.arange(12) - 5.36) * 0.01734)
        np.testing.assert_array_equal(rates, np.ones((12, 1)))
        for xyz in (train, source, velocity, targets):
            np.testing.assert_array_equal(xyz[..., :2], 0)
            np.testing.assert_array_equal(xyz.sum(axis=-2), 0)
    else:
        assert D["FROZEN"]["fingerprint"](train) == D["FROZEN"]["TRAIN_HASH"]
        theta = 0.231 + 2 * np.pi * np.arange(12) / 12
        r = 0.875 + 0.012 * np.sin(theta + 0.4)
        z = (0.043 + 0.011 * np.cos(3 * theta)) * np.exp(1j * theta)
        triangle = D["FROZEN"]["DEV10"]["aligned_triangle"]
        expected = [triangle(b, q.real, q.imag) for b, q in zip(r, z, strict=True)]
        np.testing.assert_allclose(source, expected, atol=1e-13, rtol=0)
        a, b, c = rates.T
        modes = np.array(
            [(a + b + c) / np.sqrt(3), (2 * a - b - c) / np.sqrt(6), (b - c) / np.sqrt(2)]
        )
        phi = 2 * theta + 0.4
        prescribed = np.array([0.35 * np.cos(theta), np.cos(phi), np.sin(phi)])
        prescribed /= np.linalg.norm(prescribed, axis=0)
        np.testing.assert_allclose(modes, prescribed, atol=1e-13, rtol=0)


@pytest.mark.parametrize("prior", ["train", "dev12", "dev13", "dev14", "dev15", "source"])
def test_signed_target_cannot_repeat_a_permuted_shape(monkeypatch, prior):
    frozen = D["FROZEN"]
    train, previous = frozen["D"]["split_geometries"]()
    source, velocity, targets = D["_triangles"]()
    old = {
        "train": train[5],
        "dev12": next(iter(previous["new"].values()))[3],
        "dev13": next(iter(frozen["SPARSE"]["fresh_paths"]().values()))[3],
        "dev14": next(iter(frozen["fresh_paths"]().values()))[3],
        "dev15": next(iter(D["MATCHED"]["fresh_paths"]().values()))[3],
        "source": source[4],
    }
    targets[-1, 1, -1] = old[prior][[2, 0, 1]]
    monkeypatch.setitem(D["split"].__globals__, "_triangles", lambda: (source, velocity, targets))
    with pytest.raises(ValueError, match="leaked"):
        D["split"]("H3+")


def test_unknown_molecule():
    with pytest.raises(ValueError, match="unsupported"):
        D["split"]("HeH")
