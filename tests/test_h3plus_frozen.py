"""Guard the prospective split, comparison logic, and actual PySCF results."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
D = runpy.run_path(str(ROOT / "examples/24_h3plus_frozen.py"))
IDS = [0, 1, 2, 11, 14, 72, 107, 110, 217, 157, 122]


def test_distinct_shapes_and_winding_including_closure():
    train, paths = D["geometry_split"]()
    assert train.shape == (219, 3, 3)
    assert len(paths) == 6
    assert D["MESHES"] == (28, 56, 112)
    assert D["BUDGETS"] == (9, 11)
    assert list(D["IDS"]) == IDS
    keys = D["DEV10"]["geometry_keys"]
    assert len(keys(np.concatenate(list(paths.values())))) == 672
    for name, xyz in paths.items():
        assert xyz.shape == (112, 3, 3)
        for stride in (4, 2, 1):
            curve = xyz[::stride]
            turns = 1 if name.startswith("corrugated-") else 0
            assert D["winding"](curve) == turns
            assert D["winding"](curve[::-1]) == -turns
            assert D["winding"](np.roll(curve, 7, axis=0)) == turns
    with pytest.raises(ValueError, match="seam"):
        D["winding"](train[:3])


@pytest.mark.parametrize("previous", ["train", "dev10", "dev12", "dev13", "new"])
def test_permuting_protons_does_not_hide_leakage(monkeypatch, previous):
    train, old = D["D"]["split_geometries"]()
    fresh = D["fresh_paths"]()
    sources = {
        "train": train[3],
        "dev10": next(iter(old["original"].values()))[0],
        "dev12": next(iter(old["new"].values()))[0],
        "dev13": next(iter(D["SPARSE"]["fresh_paths"]().values()))[0],
        "new": next(iter(fresh.values()))[1],
    }
    # Index 3 occurs only on the finest mesh.
    next(iter(fresh.values()))[3] = sources[previous][[2, 0, 1]]
    monkeypatch.setitem(D["geometry_split"].__globals__, "fresh_paths", lambda: fresh)
    with pytest.raises(ValueError, match="leaked"):
        D["geometry_split"]()


def test_design_and_threshold_drift_are_rejected(monkeypatch):
    env = D["geometry_split"].__globals__
    with monkeypatch.context() as patch:
        patch.setitem(env, "select_landmarks", lambda *args: IDS[::-1])
        with pytest.raises(ValueError, match="landmark"):
            D["geometry_split"]()
    monkeypatch.setitem(env["SPARSE"]["LIMITS"], "loss_mae", 1.1e-7)
    with pytest.raises(ValueError, match="retention"):
        D["geometry_split"]()


def example_path(loss, *, valid=True, dense_pass=True):
    def row(mae, errors, passed=True):
        return dict(errors=[errors] * 3, spread=0, loss_mae=mae, spectrum_rad=0, passed=passed)

    models = {
        "dense": row(1e-9, [0.002, 0.001], dense_pass),
        "selected9": row(loss, [0.001, 0.002]),
        "selected11": row(1e-8, [0.002, 0.001]),
    }
    record = {"models": models, "physical_projection_loss": [[1e-5], [3e-5]]}
    return {"physical_topology": {"pass": valid}, "records": {"3": record, "6": record}}


def test_pooled_pass_can_hide_a_family_failure_and_matched_direction_change():
    paths = {"corrugated-a": example_path(1.5e-7), "figure8-a": example_path(1e-8)}
    out = D["summarize"](paths)
    pooled = out["pooled"]["3"]["selected9"]
    assert pooled["retained"]
    assert pooled["max_paired_excess"] == pytest.approx(0.001)
    assert pooled["normalized_loss_mae"] == pytest.approx(0.004)
    assert not out["corrugated"]["3"]["selected9"]["retention"]["loss"]
    assert D["decision"](out) == {
        "selected9": ["corrugated/3", "corrugated/6"],
        "selected11": [],
    }


@pytest.mark.parametrize("invalid", [{"valid": False}, {"dense_pass": False}])
def test_failing_reference_or_dense_control_blocks_retention(invalid):
    out = D["group_summary"]({"a": example_path(1e-8, **invalid)})
    assert not out["6"]["selected9"]["retained"]
    assert not out["3"]["selected11"]["retained"]


@pytest.mark.parametrize("loss", [0, -1e-3, np.nan, np.inf])
def test_invalid_normalization_rejected(loss):
    path = example_path(1e-8)
    path["records"]["3"]["physical_projection_loss"] = [[loss], [loss]]
    with pytest.raises(ValueError, match="projection loss"):
        D["group_summary"]({"a": path})


@pytest.mark.optional
@pytest.mark.parametrize("basis", ["sto-3g", "6-31g"])
def test_live_frozen_comparison_and_refinement(basis):
    pyscf = pytest.importorskip("pyscf")
    threads = pyscf.lib.num_threads()
    try:
        pyscf.lib.num_threads(1)
        result = D["benchmark"](basis)
    finally:
        pyscf.lib.num_threads(threads)
    assert result["physical_pass"]
    designs = result["designs"]
    assert {name: design["pairs"] for name, design in designs.items()} == {
        "selected9": 1926,
        "selected11": 2343,
        "dense": 23871,
    }
    assert designs["selected9"]["ids"] == IDS[:9]
    assert designs["selected11"]["ids"] == IDS
    fixture = json.loads((ROOT / "tests/goldens/h3plus_frozen.json").read_text())[basis]
    assert result["primary_failures"] == fixture["primary_failures"]
    for n, mesh in result["meshes"].items():
        assert len(mesh["paths"]) == 6
        for path in mesh["paths"].values():
            assert np.shape(path["target"]) == (2, int(n), 3)
        for family, settings in mesh["groups"].items():
            for k, models in settings.items():
                for label, row in models.items():
                    if n == "28":
                        expected = fixture["primary"][family][k][label]
                        assert row.keys() == expected.keys()
                        for key, value in expected.items():
                            if type(value) is float:
                                assert row[key] == pytest.approx(value, rel=5e-5, abs=1e-10)
                            else:
                                assert row[key] == value
                    else:
                        value = fixture["refinement"][n][family][k][label]
                        assert row["normalized_loss_mae"] == pytest.approx(
                            value, rel=1e-4, abs=2e-9
                        )


def test_report_hashes_follow_the_imported_package_outside_checkout(tmp_path):
    from shutil import copyfile

    examples = tmp_path / "examples"
    examples.mkdir()
    for path in (ROOT / "examples").glob("2[01234]_*.py"):
        copyfile(path, examples / path.name)
    outside = runpy.run_path(str(examples / "24_h3plus_frozen.py"))
    hashes = outside["source_hashes"]()
    assert "generaldia/topology.py" in hashes
    assert "examples/24_h3plus_frozen.py" in hashes
    assert hashes == D["source_hashes"]()
    assert not (tmp_path / "generaldia").exists()
