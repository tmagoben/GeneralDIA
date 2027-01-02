"""Check the geometry-only dev19 split against the preceding LiH experiments."""

import runpy
from pathlib import Path

import numpy as np
import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
REGIONS = runpy.run_path(str(EXAMPLES / "lih_regions.py"))


def test_previous_lengths_match_all_earlier_lih_designs():
    dev18 = runpy.run_path(str(EXAMPLES / "29_lih_adaptive.py"))
    train, groups = dev18["D"]["split"]()
    r, targets = dev18["probe_lengths"]()
    offsets = np.array([0.555, 1.085, 1.615, 2.145])
    edge = 1.35 + 0.0125 * np.r_[offsets, 40 - offsets[::-1]]
    expected = np.concatenate(
        (
            train,
            groups["calibration"].ravel(),
            groups["test"].ravel(),
            dev18["PRIOR"]["probes"]()[1].ravel(),
            r,
            targets.ravel(),
            edge,
            edge - 0.006,
            edge + 0.006,
        )
    )
    assert np.unique(expected.round(9)).size == 389
    np.testing.assert_allclose(REGIONS["previous_lengths"](), np.sort(expected), rtol=0, atol=1e-14)


def test_regional_probes_span_both_edges_and_exclude_training_and_old_labels():
    r, t, slices = REGIONS["probes"]()
    assert r.shape == (40,) and t.shape == (1, 2, 40)
    assert slices == {"left": slice(0, 8), "interior": slice(8, 32), "right": slice(32, 40)}
    assert np.all(np.diff(r) > 0) and np.all(np.diff(t, axis=-1) > 0)
    assert t.min() > 1.35 and t.max() < 1.85
    np.testing.assert_allclose(t[0, 0], r - 0.006, rtol=0, atol=1e-14)
    np.testing.assert_allclose(t[0, 1], r + 0.006, rtol=0, atol=1e-14)
    np.testing.assert_allclose(r + r[::-1], 3.2, rtol=0, atol=1e-14)
    np.testing.assert_allclose(
        (r[[0, 7, 8, 31]] - 1.35) / 0.0125, [0.4813, 2.4813, 2.6131, 37.3869], rtol=0, atol=1e-13
    )
    edge = np.array([0.48, 0.98, 1.48, 1.98, 2.48])
    expected = np.r_[edge, np.arange(3, 38), 40 - edge[::-1]]
    np.testing.assert_allclose(REGIONS["score_centers"](), expected, rtol=0, atol=1e-14)
    avoid = np.r_[REGIONS["previous_lengths"](), 1.35 + 0.0125 * expected]
    new = np.r_[r, t.ravel()].round(9)
    assert np.unique(new).size == 120 and not np.intersect1d(avoid.round(9), new).size


@pytest.mark.parametrize("leak", ["previous", "center", "outside"])
def test_probe_guard_rejects_reused_targets_and_invalid_steps(monkeypatch, leak):
    env = REGIONS["probes"].__globals__
    target = REGIONS["probes"]()[1][0, 1, 7]
    if leak == "previous":
        old = REGIONS["previous_lengths"]()
        old[15] = target + 1e-12
        monkeypatch.setitem(env, "previous_lengths", lambda: old)
    elif leak == "center":
        monkeypatch.setitem(env, "score_centers", lambda: np.array([(target - 1.35) / 0.0125]))
    else:
        monkeypatch.setitem(env, "STEP", 0.0061)
    with pytest.raises(ValueError, match="repeat or out-of-domain"):
        REGIONS["probes"]()
