"""Independence, numerical guards and live two-electron regression for dev16."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
D = runpy.run_path(str(ROOT / "examples/26_transport_metric.py"))
GOLDEN = ROOT / "tests/goldens/transport_metric.json"


def test_gaps_allow_internal_crossing_and_reject_a_cut_through_it():
    e = np.array([[0, 0.2, 0.2, 0.4], [0, 0.3, 0.3, 0.5]])
    assert D["isolation"](e, (3, 4)) == {"1": 0.2, "3": 0.2}
    with pytest.raises(ValueError, match="boundary 2"):
        D["isolation"](e, (2,))
    with pytest.raises(ValueError, match="boundary 1"):
        D["isolation"]([[0, 0.0009]], ())
    with pytest.raises(ValueError, match="ordered spectrum"):
        D["isolation"](e[:, ::-1], (3,))


def test_physical_check_compares_both_signs_before_averaging():
    with pytest.raises(ValueError, match="physical projection"):
        D["physical_loss"](np.array([[1, 0.01]]), 2)
    reference = np.full((3, 2, 12), 1e-5)
    perturbed = reference.copy()
    perturbed[0, :, 0] += np.array([2e-9, -2e-9])
    with pytest.raises(ValueError, match="FCI"):
        D["evaluate"]({}, reference, perturbed)


def test_constant_or_anticorrelated_scores():
    errors = np.arange(12)
    result = D["diagnostics"](np.zeros(12), errors)
    assert result == dict(spearman=None, recall_at_3=0, relative_l1=1)
    assert D["diagnostics"](errors[::-1], errors)["spearman"] == pytest.approx(-1)


@pytest.mark.optional
def test_predictions_do_not_observe_test_frames(monkeypatch):
    pytest.importorskip("pyscf")
    env = D["predict"].__globals__
    original = env["two_electron_frame"]
    training = {key: D["PROBES"]["split"](key)[0] for key in D["SYSTEMS"]}
    seen = []

    def guard(numbers, xyz, basis, *, charge):
        key = next(key for key, config in D["SYSTEMS"].items() if config[0] == numbers)
        assert np.any(np.all(training[key] == xyz, axis=(1, 2)))
        seen.append((key, basis))
        return original(numbers, xyz, basis, charge=charge)

    monkeypatch.setitem(env, "two_electron_frame", guard)
    monkeypatch.setitem(env, "reference", lambda *_: pytest.fail("reference leakage"))
    frozen = D["run"](predict_only=True)
    assert len(seen) == 2 * (219 + 41 + 41)
    assert len(frozen["results"]) == 6
    assert all("test_gaps_hartree" not in r for r in frozen["results"])
    assert "passes_error_screen" not in frozen


@pytest.mark.optional
def test_full_local_estimates_match_independent_singlet_reference():
    pytest.importorskip("pyscf")
    reference = json.loads(GOLDEN.read_text(encoding="utf-8"))
    r = D["run"]()
    actual = D["compact"](r["results"])
    assert actual.keys() == reference.keys() and len(actual) == 8
    for key, row in actual.items():
        saved = reference[key]
        assert (row["indices"], row["pairs"]) == (saved["indices"], saved["pairs"])
        np.testing.assert_allclose(row["relative"], saved["relative"], rtol=1e-5, atol=1e-10)
        np.testing.assert_allclose(row["mae"], saved["mae"], rtol=2e-4, atol=1e-13)
        for metric, value in row["mid"].items():
            assert value == pytest.approx(saved["mid"][metric], rel=2e-4, abs=1e-6)
    assert r["passes_error_screen"] == all(
        item["mid"]["spearman"] > 0 and item["mid"]["relative_l1"] < 1
        for item in reference.values()
    )
