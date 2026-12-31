"""Directed H3+ link comparisons at fixed physical targets and different model sizes."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
DRIVER = runpy.run_path(str(ROOT / "examples/21_h3plus_manifold.py"))
GOLDEN = ROOT / "tests/goldens/h3plus_manifold.json"


def test_manifold_comparison_reuses_dev10_paths_and_excludes_equivalent_shapes():
    xyz, paths = DRIVER["split_geometries"]()
    dev10 = runpy.run_path(str(ROOT / "examples/20_h3plus_mixing.py"))
    pairs, original = dev10["split_geometries"]()
    assert xyz.shape == (219, 3, 3)
    assert np.isfinite(xyz).all() and paths.keys() == original.keys()
    for name, points in paths.items():
        np.testing.assert_allclose(points, original[name], atol=1e-12, rtol=0)
    test = np.concatenate(list(paths.values()))

    # Compare unlabeled bond triples independently of either driver's leakage guard.
    def shapes(points):
        lengths = np.linalg.norm(points - np.roll(points, 1, axis=1), axis=2)
        return {tuple(row) for row in np.sort(lengths, axis=1).round(9)}

    assert shapes(xyz) == shapes(pairs.reshape(-1, 3, 3))
    assert len(shapes(xyz)) == 39
    assert len(shapes(test)) == len(test) == 96
    assert shapes(xyz).isdisjoint(shapes(test[:, [2, 0, 1]] + 2.0))


def rotating_operators():
    """Known eigenframes with two changing transition directions and distinct endpoints."""
    angles = np.array([0.02, -0.05, 0.08, 0.01, -0.09])
    n = len(angles)
    frames = np.tile(np.eye(3), (n, 1, 1))
    for k, theta in ((1, angles), (2, np.roll(angles, 1))):
        rotation = np.tile(np.eye(3), (n, 1, 1))
        rotation[:, 0, 0] = rotation[:, k, k] = np.cos(theta)
        rotation[:, k, 0] = np.sin(theta)
        rotation[:, 0, k] = -np.sin(theta)
        frames = frames @ rotation
    eigen_ops = np.zeros((n, 4, 3, 3))
    eigen_ops[:, 0] = np.diag([-1.2, -0.6, -0.4])
    moments = np.array([[0.9, 0.2], [-0.1, 0.7], [0.4, -0.5]]) * (1 + 3 * angles[:, None, None])
    eigen_ops[:, 1:, 0, 1:] = moments
    eigen_ops[:, 1:, 1:, 0] = moments
    eigen_ops[:, 1:, 0, 0] = 0.3
    f = frames[:, None]
    return f @ eigen_ops @ f.swapaxes(-1, -2), frames


def test_padding_preserves_signed_vectors_including_both_closing_directions():
    ops, frames = rotating_operators()
    n = len(ops)
    padded = np.zeros((n, 4, 6, 6))
    padded[:, :, :3, :3] = ops
    padded[:, 0, 3:, 3:] = np.diag([0.5, 0.9, 1.2])
    # Hide the uncoupled block in a common six-dimensional basis. Truncating
    # before diagonalization would now give the wrong eigenstates.
    change, _ = np.linalg.qr(np.random.default_rng(12).normal(size=(6, 6)))
    transformed = change.T @ padded @ change

    def reference(i, j):
        # Contract the destination projector directly in the known fixed basis.
        gi, gj = frames[i, :, 0], frames[j, :, 0]
        pair = frames[j, :, 1:]
        return gi @ pair @ pair.T @ ops[j, 1:] @ gj / (gi @ gj)

    expected = np.array(
        [[reference(i, (i + 1) % n), reference((i + 1) % n, i)] for i in range(n)]
    ).transpose(1, 0, 2)
    assert np.linalg.norm(expected[:, -1].sum(axis=0)) > 1e-3
    for data in (ops, padded, transformed):
        e, d, s = DRIVER["predicted_links"](data)
        assert e.shape == (n, data.shape[-1]) and d.shape == (n, 3, 2) and s.shape == (n, 3, 3)
        np.testing.assert_allclose(e, np.linalg.eigvalsh(data[:, 0]), atol=1e-12, rtol=0)
        vectors = DRIVER["directed_vectors"](s, d)
        assert vectors.dtype == torch.float64 and vectors.shape == (2, n, 3)
        np.testing.assert_allclose(vectors, expected, atol=1e-12, rtol=0)
        # Reversing node order reverses edge order and exchanges endpoints.
        _, rd, rs = DRIVER["predicted_links"](data[::-1].copy())
        reverse = DRIVER["directed_vectors"](rs, rd)
        np.testing.assert_allclose(
            reverse, np.roll(expected[::-1, ::-1], -1, axis=1), atol=1e-12, rtol=0
        )


def test_projection_deficit_separates_retained_and_external_weight_in_both_directions():
    # Both complete local spaces may still lose weight on the opposite AO basis.
    s = np.zeros((1, 7, 7))
    s[0, 0, [0, 3, 6]] = [0.95, 0.12, 0.04]
    s[0, [4, 6], 0] = [0.06, 0.08]
    losses = DRIVER["omitted_weight"](s)
    np.testing.assert_allclose(losses["3"], [[0.0975], [0.0975]], atol=1e-12, rtol=0)
    np.testing.assert_allclose(losses["6"], [[0.0831], [0.0939]], atol=1e-12, rtol=0)
    np.testing.assert_allclose(losses["full"], [[0.0815], [0.0875]], atol=1e-12, rtol=0)
    s[0, 0, 0] = 1.0
    with pytest.raises(ValueError, match="projection"):
        DRIVER["omitted_weight"](s)


@pytest.mark.optional
@pytest.mark.parametrize("basis", ["sto-3g", "6-31g"])
def test_live_manifold_summary_matches_fixed_benchmark(basis):
    pyscf = pytest.importorskip("pyscf")
    previous = pyscf.lib.num_threads()
    try:
        pyscf.lib.num_threads(1)
        result = DRIVER["run_benchmark"](basis)
    finally:
        pyscf.lib.num_threads(previous)
    assert result["pass"], result
    expected = json.loads(GOLDEN.read_text(encoding="utf-8"))[basis]
    actual = result["summary"]
    assert expected and actual.keys() == expected.keys()
    for name, value in expected.items():
        assert np.isfinite(actual[name]), name
        if isinstance(value, int):
            assert actual[name] == value, name
        else:
            np.testing.assert_allclose(actual[name], value, rtol=2e-5, atol=1e-9, err_msg=name)


def test_crosscheck_requires_identical_paths_and_both_directions():
    check = DRIVER["crosscheck_dev10"]
    vectors = np.arange(18, dtype=float).reshape(2, 3, 3)
    result = {
        "geometry_sha256": {"circle": "abc"},
        "paths": {"circle": {"physical_vectors_e_bohr": vectors.tolist()}},
    }
    previous = {
        "pass": True,
        "geometry_sha256": {"circle": "abc"},
        "physical_vectors_e_bohr": {"circle": vectors.tolist()},
    }
    assert check(result, previous) == 0
    previous["physical_vectors_e_bohr"]["circle"][1][-1][2] += 0.125
    assert check(result, previous) == pytest.approx(0.125)
    for bad in (vectors[:1], vectors * np.nan):
        previous["physical_vectors_e_bohr"]["circle"] = bad.tolist()
        with pytest.raises(ValueError, match="both directions"):
            check(result, previous)
    previous["geometry_sha256"]["circle"] = "different"
    with pytest.raises(ValueError, match="geometry"):
        check(result, previous)
