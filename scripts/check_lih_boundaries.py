"""Recompute regional LiH error tables and verify the split using NumPy alone."""

import argparse
import json
import runpy
from itertools import combinations
from pathlib import Path

import numpy as np

REGIONS = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/lih_regions.py"))
LIMIT = 0.0005


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-14, equal_nan=False)


def spectrum(s, n):
    e = np.array(s["energies_hartree"])
    assert e.shape == (n, 5) and np.all(np.isfinite(e))
    g = np.diff(e, axis=1)
    assert np.min(g[:, [0, 1, 3]]) > 0.001 and np.max(abs(g[:, 2])) < 1e-7
    assert 0 <= s["spin_max"] < 1e-7 and 0 <= s["residual_max_hartree"] <= 1e-7


def regional_errors(p, y):
    """Sum over individual source indices independently for the three regions."""
    assert p.shape[-2:] == y.shape == (2, 40)
    assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
    a = []
    for group in (range(8), range(8, 32), range(32, 40)):
        numerator = sum(abs(p[..., i] - y[..., i]) for i in group)
        a.append(numerator / sum(y[..., i] for i in group))
    return np.array(a)


def check_basis(basis, frozen, row):
    s = row["selection"]
    expected = {"pooled_global", "pooled_spline", "regional_global", "regional_spline"}
    assert set(s["arms"]) == set(frozen["arms"]) == set(row["evaluation"]) == expected
    assert 0 <= row["mixed_spin_max_abs_hartree"] <= 1e-9
    ref = row["reference"]
    spectrum(s["spectrum"], 41)
    spectrum(ref["spectrum"], 120)
    assert 0 <= ref["overlap_max_abs"] <= 1e-9
    signed = np.array(ref["directed"])
    assert signed.shape == (1, 2, 2, 40) and np.min(signed) >= 0 and np.max(signed) <= 1
    truth = (signed[0, 0] + signed[0, 1]) / 2
    assert truth.min() > 0
    proxy = np.array(row["proxy"])
    close(row["proxy_errors"], regional_errors(proxy, truth))
    close(row["proxy_pointwise_max"], np.max(abs(proxy / truth - 1)))
    order = row["order"]
    assert len(set(order)) == len(order) == 16 and order[0] == 20
    assert all(type(j) is int and 0 <= j < 41 for j in order)
    links = {(i, j) for i, j in combinations(range(41), 2) if j - i <= 2}
    cost = {
        m: len(
            links
            | {(i, j) for i, j in combinations(range(41), 2) if i in order[:m] or j in order[:m]}
        )
        for m in range(5, 17)
    }
    assert row["control_pairs"] == cost[16]
    cells = {}
    for cell in row["grid"]:
        m, d, k = cell["count"], cell["degree"], cell["intervals"]
        assert cell["size"] == d + max(k, 1) and cell["cost"] == cost[m]
        assert 1 <= cell["condition"] < 1000 and 0 <= cell["residual"] <= 1
        cells[m, d, k] = cell
    specs = {(d, 0) for d in range(5, 16, 2)} | {
        (d, k) for d in range(3, 12, 2) for k in (5, 9, 13) if d + k <= 16
    }
    assert len(row["grid"]) == 180 and set(cells) == {
        (m, d, k) for m in range(5, 17) for d, k in specs
    }
    for cell in (*cells.values(), *row["evaluation"].values()):
        p = np.array(cell["prediction"])
        assert p.shape == (2, 2, 40)
        e = regional_errors(p, truth)
        close(e, cell["errors"])
        close(e.max(), cell["worst"])
        close(np.max(abs((p - truth) / truth)), cell["pointwise_max"])
    choices = []
    for name, a in s["arms"].items():
        other = frozen["arms"][name]
        for field in ("indices", "acquired", "cost", "degree", "intervals", "size", "satisfied"):
            assert a[field] == other[field]
        assert (
            a["acquired"] == order[: len(a["acquired"])]
            and a["indices"] == order[: len(a["indices"])]
        )
        cell = cells[len(a["indices"]), a["degree"], a["intervals"]]
        assert a["cost"]["total"] == cost[len(a["acquired"])]
        ev = row["evaluation"][name]
        close(ev["prediction"], cell["prediction"])
        assert ev["passed"] == (a["satisfied"] and ev["worst"] < LIMIT)
        if a["satisfied"] and name.startswith("regional"):
            choices.append((a["cost"]["total"], a["size"], name))
        print(
            f"{basis} {name} worst regional {ev['worst']:.6%}, pointwise {ev['pointwise_max']:.6%}"
        )
    recommended = min(choices)[-1] if choices else None
    assert recommended == s["recommended"] == frozen["recommended"]
    assert row["passed"] == (recommended is not None and row["evaluation"][recommended]["passed"])


def check(frozen, report):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    r, targets, groups = REGIONS["probes"]()
    close(report["sources"], r)
    close(report["targets"], targets[0])
    close(report["score_centers"], REGIONS["score_centers"]())
    assert report["regions"] == list(groups)
    assert report["source_sha256"] == frozen["source_sha256"]
    assert report["step"] == 0.006 and report["train_limit"] == 0.0004 and report["limit"] == LIMIT
    assert set(report["results"]) == set(frozen["results"]) == {"sto-3g", "6-31g"}
    for basis, row in report["results"].items():
        check_basis(basis, frozen["results"][basis]["selection"], row)
    assert report["passed"] == all(r["passed"] for r in report["results"].values())
    print(f"Verified 360 controls and eight fits. Preferred fits passed {report['passed']}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    check(
        json.loads(args.frozen.read_text(encoding="utf-8")),
        json.loads(args.report.read_text(encoding="utf-8")),
    )
