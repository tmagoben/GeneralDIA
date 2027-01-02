"""Protocol, gauge, leakage and physical checks for the four-electron stretch."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

D = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/27_lih_transport.py"))


def test_no_shared_lengths_and_signed_order():
    train, groups = D["split"]()
    np.testing.assert_allclose(train, np.linspace(1.35, 1.85, 41), rtol=0, atol=1e-14)
    assert set(groups) == {"calibration", "test"}
    lengths = np.concatenate([train, *[x.ravel() for x in groups.values()]])
    assert np.unique(lengths.round(9)).size == 209
    expected = np.array([-0.012, 0.012, -0.006, 0.006, -0.003, 0.003])
    for group in groups.values():
        np.testing.assert_allclose(
            group[1:] - group[0], np.tile(expected[:, None], (1, 12)), atol=1e-14
        )
    np.testing.assert_allclose(
        groups["test"][0] - groups["calibration"][0],
        np.tile([0.0125, -0.0125], 6),
        rtol=0,
        atol=1e-14,
    )


@pytest.mark.parametrize(
    "levels",
    [
        [0, 0.0005, 1, 1, 2],
        [0, 0.5, 0.5005, 0.5005, 2],
        [0, 0.5, 1, 1.001, 2],
        [0, 0.5, 1, 1, 1.0005],
    ],
)
def test_unresolved_boundary_or_broken_pair(levels):
    frame = SimpleNamespace(energies=levels, spin_square=np.zeros(5), residuals=np.zeros(5))
    with pytest.raises(ValueError, match="unresolved"):
        D["spectrum"]([frame])


def test_loss_uses_full_target_and_whole_degenerate_source_block():
    generator = np.random.default_rng(34017)
    u = np.eye(4)
    v = np.eye(4)
    for block in (u, v):
        block[2:, 2:] = np.linalg.qr(generator.normal(size=(2, 2)))[0]
    s = generator.normal(size=(3, 2, 12, 4, 4)) / 8
    raw = D["losses"](s)
    rotated = D["losses"](u @ s @ v.T)
    for key in raw:
        np.testing.assert_allclose(raw[key], rotated[key], rtol=0, atol=1e-14)
    expected = 1 - np.sum(s[..., 2:, :] ** 2, axis=(-2, -1)) / 2
    np.testing.assert_allclose(raw["pair_4"], expected)
    with pytest.raises(ValueError, match="invalid reference"):
        D["losses"](np.eye(4) * 1.1)


def test_evaluation_order(monkeypatch):
    env = D["run"].__globals__
    _, groups = D["split"]()
    events = []

    def train(basis, *args):
        events.append("train-" + basis)
        return {}, None

    def forecast(fits, data):
        events.append("predict")
        return {"ground_2": {}, "ground_4": {}}

    def physical(basis, lengths, check, translated):
        name = "test" if translated else "calibration"
        np.testing.assert_array_equal(lengths, groups[name])
        events.append(name + "-" + basis)
        return {
            "extra_ground_capture": [0.0],
            "loss": {"ground_2": [0.1], "ground_4": [0.1]},
            "li_fixed_loss": {"ground_2": [0.1], "ground_4": [0.1]},
        }

    def scale(*args):
        events.append("calibrate")
        return {}

    # The synthetic electronic solver has no installed PySCF distribution.
    version = env["version"]
    monkeypatch.setitem(env, "version", lambda p: "synthetic" if p == "pyscf" else version(p))
    monkeypatch.setitem(env, "train_models", train)
    monkeypatch.setitem(env, "predict", forecast)
    monkeypatch.setitem(env, "reference", physical)
    monkeypatch.setitem(env, "warning", lambda *args: ([0.1], [0.1]))
    monkeypatch.setitem(env["CAL"], "calibrate", scale)
    monkeypatch.setitem(
        env,
        "assess",
        lambda *args: {"warning": {"passes": False}, "derivative_to_physical": [0.01]},
    )
    report = D["run"](predict_only=True)
    assert report["packages"]["pyscf"] == "synthetic"
    training_events = ["train-sto-3g", "predict", "predict", "train-6-31g", "predict", "predict"]
    assert events == training_events
    events.clear()
    D["run"]()
    assert events == [
        *training_events,
        "calibration-sto-3g",
        "calibrate",
        "calibrate",
        "calibration-6-31g",
        "calibrate",
        "calibrate",
        "test-sto-3g",
        "test-6-31g",
    ]


@pytest.mark.optional
def test_live_sto3g_stretch_and_coordinate_control():
    pytest.importorskip("pyscf")
    row = D["run"](bases=("sto-3g",))["results"]["sto-3g"]
    assert row["training"]["indices"] == [20, 40, 0, 31, 8]
    assert row["training"]["pairs"] == 190
    assert row["extra_ground_capture_max"] < 1e-10
    assert set(row["metrics"]) == {"ground_2", "ground_4", "pair_4"}
    for metrics in row["metrics"].values():
        assert np.all(np.diff(metrics["derivative_to_fit"]) < 0)
        assert np.all(np.asarray(metrics["li_fixed_over_midpoint"]) > 0)
        assert max(metrics["fit_to_physical"]) < 0.01
