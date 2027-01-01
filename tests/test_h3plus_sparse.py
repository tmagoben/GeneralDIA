"""Check sparse links against a known Hilbert space and adversarial labels."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from generaldia import distortion_ratio, fit_sparse_transport, select_landmarks
from generaldia.electronic_structure.h3plus_frames import frame_overlap, singlet_frame
from generaldia.electronic_structure.h3plus_gram import singlet_columns
from generaldia.h3plus_sparse import MIN_AXIS_RATIO

ROOT = Path(__file__).parents[1]
D = runpy.run_path(str(ROOT / "examples/23_h3plus_sparse.py"))
FIX = runpy.run_path(str(ROOT / "tests/test_h3plus_transport.py"))
X = FIX["positions"](FIX["GRID"])
A = FIX["ANCHOR"]
Y = FIX["positions"](FIX["UNSEEN"])
IDS = select_landmarks(X, [A], 11)


@pytest.mark.parametrize("k", [3, 6])
def test_sparse_projection_matches_direct_regression_even_in_local_gauges(k):
    frames = FIX["moving_frames"](k)
    expected = FIX["gram"](FIX["explicit_prediction"](frames))
    gauges = np.linalg.qr(np.random.default_rng(51).normal(size=(len(X), k, k)))[0]
    gauges[::2, :, 0] *= -1
    change = gauges[A]
    # Permute the observed columns; the anchor need not be first.
    ids = IDS[::-1]
    result = fit_sparse_transport(X, FIX["gram"](frames @ gauges)[:, ids], ids, A)
    assert result.rank == k + 2
    assert result.distinct_pairs == len(ids) * (2 * len(X) - len(ids) - 1) // 2
    actual = FIX["gram"](result.transport.frames(Y))
    np.testing.assert_allclose(actual, change.T @ expected @ change, rtol=0, atol=2e-11)
    np.testing.assert_allclose(actual, actual.transpose(1, 0, 3, 2), atol=1e-12)
    assert np.linalg.svd(actual, compute_uv=False).max() < 1 + 1e-12
    assert np.linalg.eigvalsh(actual.transpose(0, 2, 1, 3).reshape(len(Y) * k, -1)).min() > -1e-11


def test_reject_unobserved_anchor_and_bad_indices():
    obs = FIX["gram"](FIX["moving_frames"](3))[:, IDS]
    for ids in ([], [-1], [True], [len(X)], [A, A]):
        with pytest.raises(ValueError):
            distortion_ratio(X, ids)
    for anchor in (True, -1, next(i for i in range(len(X)) if i not in IDS)):
        with pytest.raises(ValueError, match="anchor"):
            fit_sparse_transport(X, obs, IDS, anchor)
    for count in (-1, len(X) + 1, 1.0):
        with pytest.raises(ValueError, match="budget"):
            select_landmarks(X, [A], count)
    for invalid in (obs[:, :-1], obs * 0.9, obs * np.nan, obs.astype(complex), obs * 1.5):
        with pytest.raises(ValueError):
            fit_sparse_transport(X, invalid, IDS, A)


def test_reject_skew_indefinite_and_impossible_cross_blocks():
    n = len(X)
    blocks = (0.95 + 0.05 * np.eye(n))[:, :, None, None] * np.eye(3)
    b = blocks[:, IDS].copy()
    b[IDS[1], 2] = 0.25 * np.eye(3)
    with pytest.raises(ValueError, match="reciprocity"):
        fit_sparse_transport(X, b, IDS, A)
    b[IDS[2], 1] = b[IDS[1], 2]
    with pytest.raises(ValueError, match="positive semidefinite"):
        fit_sparse_transport(X, b, IDS, A)
    i = next(i for i in range(n) if i not in IDS)
    for arr, reason in [
        (blocks[:, IDS].copy(), "unit frame"),
        (np.tile(np.eye(3), (n, len(IDS), 1, 1)), "discarded"),
    ]:
        arr[i, 1] = 0.1 * np.eye(3)
        with pytest.raises(ValueError, match=reason):
            fit_sparse_transport(X, arr, IDS, A)
    weak = blocks[:, IDS].copy()
    weak[i, 0] = 0.84 * np.eye(3)
    with pytest.raises(ValueError, match="anchor projection"):
        fit_sparse_transport(X, weak, IDS, A)


def test_seed_113_missing_axis_negative_control_and_equal_budget_repair():
    train, _ = D["geometry_split"]()
    bad = [0, 1, 2, 163, 33, 17]
    good = [*bad[:-1], 124]
    assert distortion_ratio(train, bad) < 1e-12
    assert distortion_ratio(train, good) > MIN_AXIS_RATIO
    columns = np.tile(np.eye(3), (219, 6, 1, 1))
    with pytest.raises(ValueError, match="both distortion axes"):
        fit_sparse_transport(train, columns, bad, 0)
    assert fit_sparse_transport(train, columns, good, 0).distinct_pairs == 1293
    assert select_landmarks(train, [0, 1, 2])[:6] == select_landmarks(train, [0, 1, 2], 6)
    with pytest.raises(ValueError, match="both distortion axes"):
        select_landmarks(train, [0, 1, 2], 3)


def test_holdouts_are_new_and_wind_as_specified():
    train, paths = D["geometry_split"]()
    assert len(train) == 219 and len(paths) == 6
    for name, xyz in paths.items():
        assert xyz.shape == (28, 3, 3)
        a, b, c = np.linalg.norm(xyz[:, [0, 0, 1]] - xyz[:, [1, 2, 2]], axis=-1).T
        z = (2 * a - b - c) / np.sqrt(6) + 1j * (b - c) / np.sqrt(2)
        turns = np.angle(np.roll(z, -1) * z.conj()).sum() / (2 * np.pi)
        assert turns == pytest.approx(0 if name.startswith("displaced") else 1)
    with pytest.raises(ValueError, match="singular"):
        D["spectrum"](np.zeros((5, 3, 3)))


@pytest.mark.optional
def test_cross_columns_need_only_landmark_square(monkeypatch):
    pytest.importorskip("pyscf")
    import generaldia.electronic_structure.h3plus_gram as g

    fs = [singlet_frame(x, "sto-3g") for x in X[:7]]
    original = g.singlet_gram

    def limited(rows, k):
        assert len(rows) <= 3
        return original(rows, k)

    monkeypatch.setattr(g, "singlet_gram", limited)
    for ids in ([6, 2, 0], [1]):
        c = singlet_columns(fs, ids, 3)
        for i, f in enumerate(fs):
            for j, lm in enumerate(ids):
                np.testing.assert_allclose(
                    c[i, j], frame_overlap(f, fs[lm])[:3, :3], atol=2e-12, rtol=0
                )
    np.testing.assert_allclose(singlet_columns(fs[:2], [0, 1]), original(fs[:2], 6))


@pytest.mark.optional
@pytest.mark.parametrize("basis", ["sto-3g", "6-31g"])
def test_sparse_only_regression_without_dense_training_gram(basis, monkeypatch):
    pytest.importorskip("pyscf")

    def forbidden(*args):
        raise AssertionError("dense comparison requested")

    monkeypatch.setitem(D["fit_models"].__globals__, "singlet_gram", forbidden)
    data = D["benchmark"](basis)
    assert data["passed"]
    assert data["designs"]["selected11"]["pairs"] == 2343
    saved = json.loads((ROOT / "tests/goldens/h3plus_sparse.json").read_text())
    for k in ("3", "6"):
        assert list(data["summary"][k]) == ["selected11"]
        for key in ("worst", "rms", "loss_mae", "spread", "spectrum_rad"):
            assert data["summary"][k]["selected11"][key] == pytest.approx(
                saved[basis][k]["selected11"][key], rel=2e-5, abs=1e-10
            )


def test_sparse_axis_is_label_invariant_and_duplicates_are_rejected():
    train, _ = D["geometry_split"]()
    ids = select_landmarks(train, [0, 1, 2])
    assert distortion_ratio(train, ids) > 0.99
    assert distortion_ratio(train[:, [1, 2, 0]], ids) == pytest.approx(distortion_ratio(train, ids))
    assert distortion_ratio(train, [0, 1, 2]) == 0.0
    with pytest.raises(ValueError, match="duplicate"):
        select_landmarks(train, [0, 1, 1])


def test_polar_spectrum_detects_nontrivial_transport_and_is_reversal_invariant():
    theta = 0.073
    link = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    links = np.stack([link, np.eye(2), 0.98 * link])
    expected = np.array([2 * theta, 2 * theta])
    for arr in (links, links[::-1].swapaxes(1, 2)):
        assert D["spectrum"](arr) == pytest.approx(expected)


def test_retention_flags_loss_failure_even_for_accurate_optics():
    def row(loss):
        return dict(
            errors=[[0.001, 0.001]] * 3, spread=0, loss_mae=loss, spectrum_rad=0, passed=True
        )

    models = {"dense": row(1e-9), "selected6": row(2e-7)}
    summary = D["summary"](
        {"loop": {"records": {k: {"models": models} for k in ("3", "6")}}}, models
    )
    entry = summary["6"]["selected6"]
    assert entry["passed"] and not entry["retained"]
    assert entry["retention"] == dict(optical=True, loss=False, spectrum=True)


@pytest.mark.optional
@pytest.mark.parametrize("basis", ["sto-3g", "6-31g"])
def test_nested_budget_and_dense_controls(basis):
    pytest.importorskip("pyscf")
    data = D["benchmark"](basis, compare=True)
    expected = json.loads((ROOT / "tests/goldens/h3plus_sparse.json").read_text())[basis]
    assert data["passed"]
    assert data["designs"]["dense"]["pairs"] == 23871
    for m in range(6, 12):
        row = data["designs"][f"selected{m}"]
        assert row["ids"] == data["designs"]["selected11"]["ids"][:m]
        assert row["pairs"] == 23871 - (219 - m) * (218 - m) // 2
    for k, models in data["summary"].items():
        assert models.keys() == expected[k].keys()
        for label, result in models.items():
            for metric in ("worst", "rms", "loss_mae", "spread", "spectrum_rad"):
                assert result[metric] == pytest.approx(
                    expected[k][label][metric], rel=2e-5, abs=1e-10
                )
            if label != "dense":
                assert result["retention"] == expected[k][label]["retention"]
                assert result["retained"] == expected[k][label]["retained"]


def test_rank_deficient_training_geometry_rejected():
    train, _ = D["geometry_split"]()
    ids = select_landmarks(train, [0, 1, 2])
    x = train[ids]
    with pytest.raises(ValueError, match="rank-deficient"):
        fit_sparse_transport(x, np.tile(np.eye(3), (11, 11, 1, 1)), list(range(11)), 0)
