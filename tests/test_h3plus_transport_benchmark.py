"""Regression checks for the learned, orthogonal and identity H3+ links."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DRIVER = runpy.run_path(str(ROOT / "examples/22_h3plus_transport.py"))


def test_disagreement_detects_opposite_vectors_despite_equal_prediction_errors():
    target = np.ones((2, 3, 3))
    rows = {}
    for a, sign in zip(DRIVER["ANCHORS"], (-1, 1, 1), strict=True):
        rows[a] = {
            "modes": {
                m: {
                    "relative_errors": [0.05, 0.05],
                    "vectors_e_bohr": target * (1 + 0.05 * sign),
                    "omitted_weight_mae": 0,
                }
                for m in DRIVER["MODES"]
            }
        }
    path = {"physical_vectors_e_bohr": target, "models": {"3": rows}}
    result = DRIVER["summarize"]({"one": path}, 3)
    assert result["improved"] == 0 and result["comparisons"] == 6
    assert result["learned"]["max_anchor_disagreement"] == pytest.approx(0.1)


def test_original_identity_check_rejects_modified_prediction_and_wrong_endpoint_shapes():
    vectors = np.ones((2, 16, 3))
    old, current = {}, {}
    for k in ("3", "6"):
        current[k] = {}
        for a in DRIVER["ANCHORS"]:
            old.setdefault(a, {})[k] = {"vectors_e_bohr": vectors.copy()}
            current[k][a] = {"modes": {"identity": {"vectors_e_bohr": vectors.copy()}}}
    metadata = {"geometry_sha256": {"train": "x", "one": "y"}, "basis": "sto-3g"}
    physical = {"physical_vectors_e_bohr": vectors}
    dev11 = {
        **metadata,
        "pass": True,
        "paths": {"one": {**physical, "models_by_anchor_angstrom": old}},
    }
    dev12 = {**metadata, "paths": {"original": {"one": {**physical, "models": current}}}}
    check = DRIVER["check_dev11"]
    assert check(dev12, dev11) == 0
    old["0.900"]["6"]["vectors_e_bohr"][1, -1, -1] += 1e-5
    with pytest.raises(ValueError, match="vectors changed"):
        check(dev12, dev11)
    for bad in (vectors[:1], vectors * np.nan):
        old["0.900"]["6"]["vectors_e_bohr"] = bad
        with pytest.raises(ValueError, match="matching finite"):
            check(dev12, dev11)


@pytest.mark.optional
@pytest.mark.parametrize("basis", ["sto-3g", "6-31g"])
def test_live_transport_matches_saved_results(basis):
    pyscf = pytest.importorskip("pyscf")
    threads = pyscf.lib.num_threads()
    try:
        pyscf.lib.num_threads(1)
        result = DRIVER["run_benchmark"](basis)
    finally:
        pyscf.lib.num_threads(threads)
    assert result["pass"] and result["training_frames"] == 219
    saved = json.loads((ROOT / "tests/goldens/h3plus_transport.json").read_text(encoding="utf-8"))
    for split, n in (("original", 6), ("new", 4)):
        assert len(result["paths"][split]) == n
        for k in ("3", "6"):
            actual = result["summary"][split][k]
            expected = saved[basis][split][k]
            assert actual["comparisons"] == 2 * n * 3
            assert actual["improved"] == expected["improved"]
            for mode in ("identity", "orthogonal", "learned"):
                for metric in ("worst", "rms", "max_anchor_disagreement", "omitted_weight_mae"):
                    np.testing.assert_allclose(
                        actual[mode][metric],
                        expected[mode][metric],
                        rtol=2e-5,
                        atol=1e-10,
                        err_msg=f"{basis} {split} {k} {mode} {metric}",
                    )
                for anchor in DRIVER["ANCHORS"]:
                    np.testing.assert_allclose(
                        actual[mode]["worst_by_anchor"][anchor],
                        expected[mode]["worst_by_anchor"][anchor],
                        rtol=2e-5,
                        atol=1e-10,
                    )
