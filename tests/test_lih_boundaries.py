"""Dev19 score, ordering, measurement ledger and frozen LiH choices."""

import runpy
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

B = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/30_lih_boundaries.py"))
F = B["F"]


def test_splines_order_and_equal_size_controls():
    local = F["LOCAL"]
    assert len(local) == 9 and len(set(local)) == 9
    assert list(local) == sorted(local, key=lambda s: (sum(s), s[0]))
    sizes = {d + 1 for d, _ in F["GLOBAL"]}
    for spec in local:
        train = 1.35 + 0.0125 * np.arange(41)
        x, dx = F["features"](train, spec)
        assert x.shape == dx.shape == (41, sum(spec))
        assert x.shape[1] in sizes
        assert np.linalg.cond(x) < 1000


def test_regional_score_keeps_a_short_edge_from_being_diluted():
    y = np.ones((2, 45))
    p = np.ones((2, 2, 45))
    p[1, 0, 0] += 0.005
    p[0, 1, -1] -= 0.003
    a = F["relative_errors"](p, y, F["REGIONAL"])
    assert a.shape == (3, 2, 2)
    assert np.max(a[0]) == pytest.approx(0.001)
    assert np.max(a[-1]) == pytest.approx(0.0006)
    assert np.max(a[1]) == 0
    assert F["relative_errors"](p, y, {"all": slice(None)}).max() < 0.0004
    for i, j in [(p[0], y), (p, np.zeros_like(y)), (p, np.zeros(45)), (-p, y), (p * np.nan, y)]:
        with pytest.raises(ValueError):
            F["relative_errors"](i, j, F["REGIONAL"])


def test_regional_preference_uses_only_training_success_cost_and_size():
    a = {"satisfied": True, "cost": {"total": 398}, "size": 14}
    b = {"satisfied": True, "cost": {"total": 398}, "size": 14}
    arms = {"regional_spline": b, "regional_global": a}
    assert F["preference"](arms) == "regional_global"
    b["size"] = 12
    assert F["preference"](arms) == "regional_spline"
    a["cost"]["total"] = 371
    assert F["preference"](arms) == "regional_global"
    a["satisfied"] = False
    assert F["preference"](arms) == "regional_spline"
    b["satisfied"] = False
    assert F["preference"](arms) is None


def test_new_links_are_counted_even_if_no_endpoint_has_been_chosen():
    for ids in [[20], [20, 40, 0, 31, 8, 36]]:
        c = {ij for ij in combinations(range(41), 2) if set(ids).intersection(ij)}
        s = {ij for ij in combinations(range(41), 2) if ij[1] - ij[0] <= 2}
        assert F["ledger"](ids, True) == dict(
            columns=len(c), links=79, extra=len(s - c), total=len(s | c)
        )
        change = F["ledger"](ids, True)["total"] - F["ledger"](ids, False)["total"]
        assert change == (2 if len(ids) == 1 else 0)


def test_primary_flag_cannot_switch_to_a_better_test_result():
    truth = np.ones((2, 40)) * 0.1
    p = np.stack((truth, truth))
    bad = p.copy()
    bad[1, 1, 0] *= 1.006
    row = {
        "reference": {"directed": [[truth, truth]]},
        "grid": [],
        "proxy": truth,
        "selection": {
            "arms": {"chosen": {"satisfied": True}, "other": {"satisfied": True}},
            "recommended": "chosen",
        },
        "evaluation": {"chosen": {"prediction": bad}, "other": {"prediction": p}},
    }
    B["evaluate"](row, B["R"]["probes"]()[2])
    assert not row["passed"] and row["evaluation"]["other"]["passed"]
    assert row["evaluation"]["chosen"]["worst"] == pytest.approx(0.006 / 8)
    assert row["evaluation"]["chosen"]["pointwise_max"] == pytest.approx(0.006)


@pytest.mark.optional
@pytest.mark.parametrize(
    "basis,expected",
    [
        ("sto-3g", [(5, 7, 0, 253), (5, 5, 5, 253), (6, 7, 0, 284), (6, 5, 5, 284)]),
        ("6-31g", [(10, 11, 0, 398), (10, 3, 9, 398), (10, 13, 0, 398), (10, 5, 9, 398)]),
    ],
)
def test_frozen_fits_use_only_training_lengths(basis, expected, monkeypatch, tmp_path):
    pytest.importorskip("pyscf")
    solve = F["D"]["solve"]
    calls = []

    def training(b, r):
        calls.append(b)
        np.testing.assert_array_equal(r, 1.35 + 0.0125 * np.arange(41))
        return solve(b, r)

    def forbidden(*args):
        pytest.fail("control or reference queried before freezing")

    monkeypatch.setitem(F["D"], "solve", training)
    monkeypatch.setitem(F["R"], "probes", forbidden)
    monkeypatch.setitem(F["P"], "physical", forbidden)
    datafile = tmp_path / "test.npz"
    s = B["run"](select_only=True, archive=datafile, bases=(basis,))["results"][basis]["selection"]
    assert calls == [basis] and s["recommended"] == "regional_global"
    with np.load(datafile, allow_pickle=False) as data:
        for (name, a), ref in zip(s["arms"].items(), expected, strict=True):
            assert a["satisfied"] and a["acquired"] == a["indices"]
            assert (len(a["indices"]), a["degree"], a["intervals"], a["cost"]["total"]) == ref
            np.testing.assert_array_equal(data[f"{basis}_{name}_indices"], a["indices"])
            for i, t in enumerate(a["trials"]):
                assert (t["eligible"] and t["score"] < 0.0004) == (i == len(a["trials"]) - 1)
