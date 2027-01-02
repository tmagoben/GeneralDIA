"""Audit the frozen BeH2 choices and recompute all validation errors with NumPy."""

import argparse
import json
from copy import deepcopy
from math import comb
from pathlib import Path

import numpy as np

LIMIT = 0.0005
PATHS = {
    "symmetric": (0.12, 0, 0),
    "asymmetric": (0, 0.10, 0),
    "bend": (0, 0, np.deg2rad(24)),
    "mixed": (0.10, 0.08, np.deg2rad(18)),
}
MODELS = {"global7": (7, 0), "spline5": (3, 5), "global11": (11, 0), "spline9": (3, 9)}
FLAGS = ("regional_pass", "pointwise_pass")


def array(data, shape):
    a = np.asarray(data)
    assert a.shape == shape and a.dtype.kind in "iuf" and np.isfinite(a).all()
    return a


def close(data, expected, tol=2e-14):
    actual = array(data, np.shape(expected))
    np.testing.assert_allclose(actual, expected, atol=tol, rtol=0, equal_nan=False)


def screen(record, n):
    e = array(record["energies"], (n, 7))
    gaps = np.diff(e, axis=1).min(axis=0)
    assert gaps.min() >= -1e-10
    close(record["minimum_gaps"], gaps)
    for key in ("spin_max", "residual_max"):
        assert 0 <= record[key] <= 1e-7
    allowed = set()
    for k in (3, 5):
        sigma = record["anchor_min"][str(k)]
        assert 0 <= sigma <= 1 + 1e-9
        if min(gaps[0], gaps[k - 1]) > 0.001 and sigma >= 0.85:
            allowed.add(k)
    return allowed


def check_training(frozen):
    assert frozen["limit"] == LIMIT and frozen["step"] == 0.025
    assert 0 <= frozen["central_spin_check"] <= 1e-8
    close(frozen["train"], np.arange(-10, 11) / 10)
    close(frozen["centers"], np.linspace(-0.975, 0.975, 81))
    assert set(frozen["cost"]) == {"sto-3g", "6-31g"}
    for basis, n in (("sto-3g", 7), ("6-31g", 13)):
        cost = frozen["cost"][basis]
        dim = comb(n, 3) ** 2
        assert cost["orbitals"] == n and cost["determinants"] == dim
        assert cost["singlets"] == dim - comb(n, 4) * comb(n, 2)
        assert cost["dense_bytes"] == 8 * dim**2
        array(cost["rhf_energies"], (9,))
    paths = frozen["paths"]
    assert set(paths) == set(PATHS)
    common = {3, 5}
    for name, row in paths.items():
        close(row["direction"], PATHS[name])
        checks = array(row["spin_checks"], (2,))
        assert 0 <= checks.min() <= checks.max() <= 1e-8
        common &= screen(row["training"], 21)
        e = np.array(row["training"]["energies"])
        close(e[10], paths["symmetric"]["training"]["energies"][10])
        if name in ("asymmetric", "bend"):
            close(e, e[::-1], 1e-8)
    window = max(common, default=None)
    assert frozen["window"] == window
    return window


def check_split(report):
    pos = np.array([0.073, 0.239, 0.467, 0.711, 0.913, 0.974])
    src = np.r_[-pos[::-1], pos]
    close(report["sources"], src)
    close(report["targets"], np.stack([src - 0.025, src + 0.025]))
    u = np.r_[report["train"], src, np.ravel(report["targets"])]
    assert len(np.unique(u.round(9))) == 57
    # The three internal coordinates define distinct geometries on this domain.
    coordinates = np.vstack([np.outer(u, direction) for direction in PATHS.values()])
    assert len(np.unique(coordinates.round(9), axis=0)) == 225


def check_path(name, row, k):
    assert row["pairs"] == 210 and set(row["models"]) == set(MODELS)
    proxy = array(row["proxy"], (2, 81))
    assert proxy.min() > 0
    scores = {}
    for key, (degree, intervals) in MODELS.items():
        m = row["models"][key]
        assert (m["degree"], m["intervals"]) == (degree, intervals)
        assert k <= m["rank"] <= 21 * k
        pred = array(m["proxy_prediction"], (2, 2, 81))
        assert pred.min() >= 0
        score = np.max(abs(pred - proxy) / proxy)
        close(m["score"], score)
        scores[key] = (score, degree + max(1, intervals), bool(intervals))
    choice = min(scores, key=scores.get)
    assert choice == row["chosen"]
    ref = row.pop("reference")
    isolated = k in screen(ref["spectrum"], 36)
    assert ref["isolated"] is isolated and 0 <= ref["overlap_max"] <= 1e-9
    block = array(ref["overlaps"], (2, 12, k, k))
    assert np.linalg.svd(block, compute_uv=False).max() <= 1 + 1e-9
    lost = np.maximum(0, 1 - np.sum(block**2, axis=-1))
    signed = np.stack((lost[..., 0], lost[..., 1:].mean(axis=-1)), axis=1)
    close(ref["directed"], signed)
    y = signed.mean(axis=0)
    assert y.min() > 0
    for key, m in row["models"].items():
        p = array(m.pop("prediction"), (2, 2, 12))
        assert p.min() >= 0
        diff = abs(p - y)
        peaks = (diff / y).max(axis=(0, 1))
        regional = np.stack(
            [
                diff[..., i:j].sum(axis=-1) / y[..., i:j].sum(axis=-1)
                for i, j in ((0, 2), (2, 10), (10, 12))
            ]
        )
        close(m.pop("regional"), regional)
        close(m.pop("worst"), regional.max())
        close(m.pop("peak"), peaks.max())
        assert m.pop("misses") == int(np.sum(peaks >= LIMIT))
        if key == choice:
            flags = (float(regional.max()) < LIMIT, float(peaks.max()) < LIMIT)
            print(f"{name} {key}   worst regional {regional.max():.6%}   peak {peaks.max():.6%}")
    for key, flag in zip(FLAGS, flags, strict=True):
        assert row.pop(key) is flag
    return isolated, *flags


def check(frozen, report):
    if not __debug__:
        raise RuntimeError("Run this audit with assertions enabled")
    # Reject nonfinite numbers even in metadata. Strip only post-freeze values
    # from a copy and require an exact match with the independent decision file.
    json.dumps(report, allow_nan=False)
    expected = json.dumps(frozen, sort_keys=True, allow_nan=False)
    data = deepcopy(report)
    k = check_training(frozen)
    if k is None:
        assert all(data[key] is False for key in ("states_pass", *FLAGS))
        assert all("models" not in row for row in data["paths"].values())
        assert json.dumps(data, sort_keys=True) == expected
        print("Verified training screen. Neither candidate state window qualifies.")
        return
    check_split(data)
    del data["sources"], data["targets"]
    outcomes = [check_path(name, data["paths"][name], k) for name in PATHS]
    states, regional, pointwise = map(all, zip(*outcomes, strict=True))
    assert data.pop("states_pass") is states
    assert data.pop("regional_pass") is (states and regional)
    assert data.pop("pointwise_pass") is (states and pointwise)
    assert json.dumps(data, sort_keys=True) == expected
    print(
        f"Verified 16 fits at K={k}. State isolation {states}, "
        f"regional pass {states and regional}, pointwise pass {states and pointwise}."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    check(
        json.loads(args.selection.read_text(encoding="utf-8")),
        json.loads(args.report.read_text(encoding="utf-8")),
    )
