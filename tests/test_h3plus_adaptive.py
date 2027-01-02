"""Regression and leakage checks for the adaptive H3+ experiment."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
D = runpy.run_path(str(ROOT / "examples/25_h3plus_adaptive.py"))
FIXTURE = ROOT / "tests/goldens/h3plus_adaptive.json"


def test_both_meshes_match_including_closure_and_reject_a_broken_step():
    _, paths = D["PATHS"]["geometry_split"]()
    steps = []
    for n in (28, 14):
        mesh, stats = D["mesh_paths"](paths, n)
        assert stats["step_mismatch_angstrom"] <= 1e-12
        steps.append(stats["rms_bond_step_angstrom"])
        for name, curve in mesh.items():
            np.testing.assert_array_equal(curve, paths[name][:: 28 // n])
    assert 1.9 < steps[1] / steps[0] < 2
    next(iter(paths.values()))[0, 0, 0] += 1e-4
    with pytest.raises(ValueError, match="increments"):
        D["mesh_paths"](paths, 14)


def test_raw_bound_rejects_tampering_on_a_pair_outside_observed_columns():
    columns = np.tile(np.eye(3), (4, 1, 1, 1))
    gram = np.tile(np.eye(3), (4, 4, 1, 1))
    assert D["bound_audit"](columns, [0], gram)["pairs_checked"] == 6
    gram[1, 3] *= 0.99
    gram[3, 1] *= 0.99
    with pytest.raises(ValueError, match="bound violated"):
        D["bound_audit"](columns, [0], gram)


@pytest.mark.optional
def test_training_only_never_evaluates_comparators_or_new_paths(monkeypatch):
    pytest.importorskip("pyscf")

    def forbidden(*args):
        raise AssertionError("training-only run queried a comparator or validation label")

    env = D["run"].__globals__
    for name in ("singlet_gram", "fit_comparison", "select_landmarks"):
        monkeypatch.setitem(env, name, forbidden)
    monkeypatch.setitem(D["PATHS"], "geometry_split", forbidden)
    monkeypatch.setitem(D["D"], "physical_reference", forbidden)
    report = D["run"](acquire_only=True)
    assert report["acquisition_pass"]
    assert "primary_retained" not in report
    expected = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for r in report["results"]:
        assert "meshes" not in r
        design = r["designs"]["adaptive"]
        saved = expected[r["basis"]]
        assert design["ids"] == saved["ids"]
        assert design["pairs"] == saved["pairs"]
        for step in r["trace"]:
            ok = max(step["worst_three"], step["worst_six"]) <= 2.5e-5
            assert (ok and step["axis_ratio"] >= 0.15) == (step["next_index"] is None)


@pytest.mark.optional
@pytest.mark.parametrize("basis", ["sto-3g", "6-31g"])
def test_physical_scores_against_frozen_fixture(basis):
    pytest.importorskip("pyscf")
    train, paths = D["PATHS"]["geometry_split"]()
    r = D["benchmark"](train, paths, basis)
    assert r["physical_pass"] and r["satisfied"]
    assert r["designs"]["preceding"]["ids"] == r["designs"]["adaptive"]["ids"][:-1]
    assert set(r["bound_audit"]) == {"3", "6"}
    for k, row in r["bound_audit"].items():
        assert row["pairs_checked"] == 23871
        assert row["max_bound_excess"] <= 1e-9
        assert row["max_block_error"] <= row["rho"] + 1e-9
        metric = "worst_three" if k == "3" else "worst_six"
        assert row["rho"] == pytest.approx(r["trace"][-1][metric], abs=1e-12)
    actual = D["compact"]([r])[basis]
    saved = json.loads(FIXTURE.read_text(encoding="utf-8"))[basis]
    assert actual["ids"] == saved["ids"]
    for n in ("28", "14"):
        previous = saved["meshes"][n]
        current = actual["meshes"][n]
        assert current["failures"] == previous["failures"]
        assert current["groups"].keys() == previous["groups"].keys()
        for group, cutoffs in current["groups"].items():
            for k, models in cutoffs.items():
                expected = previous["groups"][group][k]
                assert models.keys() == expected.keys()
                for label, values in models.items():
                    np.testing.assert_allclose(values, expected[label], rtol=1e-4, atol=1e-10)
