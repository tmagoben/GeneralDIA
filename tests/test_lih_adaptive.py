"""Test selection, the separation of stages, and the dev18 overlap ledger."""

import runpy
from pathlib import Path

import numpy as np
import pytest

D = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/29_lih_adaptive.py"))


def test_disjoint_signed_steps_and_rejection_of_a_leaked_shape(monkeypatch):
    r, t = D["probe_lengths"]()
    assert len(r) == 24 and t.shape == (2, 2, 24)
    np.testing.assert_allclose(t[:, 0], r - np.array([[0.006], [0.012]]))
    np.testing.assert_allclose(t[:, 1], r + np.array([[0.006], [0.012]]))
    train, old = D["PRIOR"]["probes"]()
    old[0, 0] = t[1, 1, 4]
    monkeypatch.setitem(D["PRIOR"], "probes", lambda: (train, old))
    with pytest.raises(ValueError, match="repeat"):
        D["probe_lengths"]()


def test_score_preserves_both_methods_and_both_source_blocks():
    truth = np.ones((2, 2, 24))
    p = np.ones((2, 2, 2, 24))
    p[1, 0, 1, 1] = 2
    p[0, 1, 0, 2] = 0.5
    target = np.zeros((2, 2, 2))
    target[1, 0, 1] = 1 / 24
    target[0, 1, 0] = 0.5 / 24
    np.testing.assert_array_equal(D["errors"](p, truth), target)
    for a, b in [(p[:, 0], truth), (p, np.zeros_like(truth)), (p * np.nan, truth)]:
        with pytest.raises(ValueError):
            D["errors"](a, b)


def test_stencil_union_matches_exact_physical_budget():
    for ids in ([20], [20, 40, 0, 31, 8], [20, 0, 40, 9, 32, 26, 4, 15, 37, 23], list(range(41))):
        links = {tuple(sorted([i, i + j])) for i in range(2, 39) for j in (-2, -1, 1, 2)}
        assert len(links) == 77
        used = {tuple(sorted([i, j])) for i in ids for j in range(41) if i != j}
        assert D["cost"](ids, 41) == {
            "columns": len(used),
            "additional": len(links - used),
            "total": len(links | used),
        }


def test_comparisons_start_only_after_both_selections(monkeypatch):
    events = []
    env = D["run"].__globals__

    def select(basis):
        events.append(basis)
        return {"satisfied": True}, basis

    def sweep(_selection, basis, _r):
        events.append("sweep " + basis)
        return {}

    def physical(basis, *_):
        events.append("reference " + basis)

    # The synthetic electronic solver has no installed PySCF distribution.
    version = env["version"]
    monkeypatch.setitem(env, "version", lambda p: "synthetic" if p == "pyscf" else version(p))
    monkeypatch.setitem(env, "select", select)
    monkeypatch.setitem(env, "sweep", sweep)
    monkeypatch.setitem(env, "physical", physical)
    monkeypatch.setitem(env, "evaluate", lambda row: row.update(selected_worst=[0.001, 0.001]))
    report = D["run"]()
    assert report["packages"]["pyscf"] == "synthetic"
    assert not report["passed"]
    assert events == [
        "sto-3g",
        "6-31g",
        "sweep sto-3g",
        "sweep 6-31g",
        "reference sto-3g",
        "reference 6-31g",
    ]


@pytest.mark.optional
@pytest.mark.parametrize(
    "basis,ids,d,cost",
    [
        ("sto-3g", [20, 40, 0, 31, 8], 7, 253),
        ("6-31g", [20, 0, 40, 9, 32, 26, 4, 15, 37, 23], 11, 398),
    ],
)
def test_selection_never_queries_probes_or_sweep(basis, ids, d, cost, monkeypatch):
    pytest.importorskip("pyscf")
    env = D["run"].__globals__

    def fail(*_):
        pytest.fail("held-out data or control queried before decision")

    for key in ("probe_lengths", "physical", "sweep"):
        monkeypatch.setitem(env, key, fail)
    actual = D["D"]["solve"]

    def guarded(b, lengths):
        assert b == basis
        np.testing.assert_array_equal(lengths, D["D"]["split"]()[0])
        return actual(b, lengths)

    monkeypatch.setitem(D["D"], "solve", guarded)
    r = D["run"](select_only=True, bases=(basis,))["results"][basis]["selection"]
    assert r["satisfied"] and r["indices"] == r["acquired"] == ids
    assert r["degree"] == d and r["cost"]["total"] == cost
    for i, t in enumerate(r["trials"]):
        passes = t["score"] < 0.0004 and t["residual"] <= 2.5e-5
        assert passes == (i == len(r["trials"]) - 1)


@pytest.mark.parametrize("steps", [1, 2])
def test_single_boundary_step_and_primary_pair_have_consistent_axes(monkeypatch, steps):
    env = D["physical"].__globals__
    monkeypatch.setitem(env["D"], "solve", lambda _, r: list(r))
    monkeypatch.setitem(env["D"], "spectrum", lambda _: {})
    monkeypatch.setitem(env, "determinant_overlap", lambda i, j: np.eye(4) * np.cos(i - j))
    monkeypatch.setitem(env["D"]["CHECKS"], "cross_check", env["determinant_overlap"])
    r = np.array([1.36, 1.52, 1.84])
    delta = np.array([0.004, 0.008])[:steps]
    targets = r + np.outer(delta, (-1, 1))[..., None]
    result = D["physical"]("synthetic", r, targets)
    expected = np.broadcast_to(np.sin(delta[:, None, None, None]) ** 2, (steps, 2, 2, 3))
    np.testing.assert_allclose(result["directed"], expected, rtol=0, atol=1e-14)
