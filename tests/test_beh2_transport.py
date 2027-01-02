"""Test the BeH2 split, retained-space logic and four-way predictive comparison."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

D = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/32_beh2_feasibility.py"))
T = D["T"]


def test_fresh_geometries_and_size_budget(monkeypatch):
    r, t = T["probes"]()
    np.testing.assert_allclose(t, np.stack([r - 0.025, r + 0.025]))
    assert r.shape == (12,) and len(np.unique(np.r_[r, t.ravel(), T["TRAIN"]].round(9))) == 57
    assert T["dimensions"](7) == dict(
        orbitals=7, determinants=1225, singlets=490, dense_bytes=12005000
    )
    assert T["dimensions"](13)["singlets"] == 26026
    assert T["dimensions"](13)["determinants"] == 81796
    monkeypatch.setitem(T["DIRECTIONS"], "mixed", T["DIRECTIONS"]["symmetric"])
    with pytest.raises(ValueError, match="duplicate"):
        T["probes"]()


def test_common_window_never_cuts_a_pair_and_uses_worst_path():
    frame = SimpleNamespace(
        energies=np.array([0, 0.1, 0.1, 0.2, 0.2, 0.3, 0.35]),
        spin_square=np.zeros(7),
        residuals=np.zeros(7),
    )
    full = T["screen"]([frame], np.eye(7)[None])
    assert T["common_window"]([full]) == 5
    compromised = np.eye(7)
    compromised[4, 4] = 0.849
    partial = T["screen"]([frame], compromised[None])
    assert T["common_window"]([full, partial]) == 3
    partial["minimum_gaps"][2] = 0.001
    assert T["common_window"]([full, partial]) is None
    full["minimum_gaps"][0] = 0.0009
    assert T["common_window"]([full]) is None
    frame.spin_square[6] = 6.0
    with pytest.raises(ValueError, match="invalid"):
        T["screen"]([frame], np.eye(7)[None])


def test_selector_stable_ties_and_no_switch_on_test_labels():
    candidates = {
        "spline5": {"score": 0.02, "degree": 3, "intervals": 5},
        "global11": {"score": 0.02, "degree": 11, "intervals": 0},
        "global7": {"score": 0.02, "degree": 7, "intervals": 0},
    }
    assert T["choose"](candidates) == "global7"
    y = np.full((2, 12), 0.1)
    for rec in candidates.values():
        rec["prediction"] = np.stack([y, y])
    candidates["global7"]["prediction"][1, 1, 0] *= 1.0008
    row = {"models": candidates, "chosen": "global7", "reference": {"directed": [y, y]}}
    T["evaluate"](row)
    assert row["regional_pass"] and not row["pointwise_pass"]
    assert row["chosen"] == "global7"
    assert candidates["global7"]["worst"] == pytest.approx(0.0004)
    assert candidates["global7"]["misses"] == 1
    candidates["spline5"]["score"] = np.nan
    with pytest.raises(ValueError):
        T["choose"](candidates)


def test_rotating_frames_transfer_excited_block_gauge():
    train = T["TRAIN"]
    w = np.array([0.24, 0.39, 0.51])
    c = np.cos((train[:, None, None] - train[None, :, None]) * w)[..., None] * np.eye(3)
    energies = np.tile([-0.5, 0.2, 0.2], (len(train), 1))
    # The faster artificial rotation violates the 0.85 anchor cutoff.
    unstable = c.copy()
    unstable[:, :, 2, 2] = np.cos(0.57 * (train[:, None] - train[None, :]))
    with pytest.raises(ValueError, match="anchor projection"):
        T["fit"](unstable, energies, 3)
    selection, models, ham = T["fit"](c, energies, 3)
    assert set(models) == set(T["MODELS"]) and selection["chosen"] in models
    r = T["probes"]()[0]
    expected = np.stack([(w * 0.025) ** 2, np.sin(w * 0.025) ** 2])
    expected = np.stack([expected[:, 0], expected[:, 1:].mean(axis=1)], axis=1)
    for name, m in models.items():
        spec = T["MODELS"][name]
        p = T["predict"](m, spec, ham, r)
        np.testing.assert_allclose(
            p, np.broadcast_to(expected[..., None], p.shape), rtol=0.001, atol=1e-10
        )
        with pytest.raises(ValueError):
            T["predict"](m, spec, ham, [0.976])
    theta = np.linspace(-1.9, 0.8, len(train))
    q = np.tile(np.eye(3), (len(train), 1, 1))
    q[:, 1:, 1:] = np.array(
        [[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]]
    ).transpose(2, 0, 1)
    changed = q[:, None] @ c @ q[None, :].swapaxes(-1, -2)
    _, rotated, other = T["fit"](changed, energies, 3)
    for name, m in models.items():
        spec = T["MODELS"][name]
        np.testing.assert_allclose(
            T["predict"](m, spec, ham, r),
            T["predict"](rotated[name], spec, other, r),
            rtol=1e-8,
            atol=2e-12,
        )


def test_no_evaluation_on_failed_screen_or_training_only(monkeypatch):
    env = D["run"].__globals__

    def forbidden():
        pytest.fail("test probes accessed before selection")

    monkeypatch.setitem(T, "probes", forbidden)
    monkeypatch.setitem(env, "prepare", lambda: ({"window": None}, None, {}))
    assert not D["run"]()["states_pass"]
    monkeypatch.setitem(env, "freeze", lambda _: ({"window": 5}, None, {}))
    assert D["run"](train_only=True) == {"window": 5}
