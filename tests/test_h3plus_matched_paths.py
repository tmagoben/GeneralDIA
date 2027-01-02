"""Geometry-only tests of the paired dev15 H3+ paths."""

import runpy
from pathlib import Path

import numpy as np
import pytest

D = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/h3plus_matched_paths.py"))


def test_signed_steps_match_including_closure_and_angles_are_nonuniform():
    train, paths = D["geometry_split"]()
    assert train.shape == (219, 3, 3) and len(paths) == 6
    for bond in (0.858, 0.874, 0.892):
        pair = []
        for family, turns, shift in (("enclosing", 1, 0), ("displaced", 0, 0.051)):
            xyz = paths[f"{family}-{bond}"]
            assert xyz.shape == (28, 3, 3)
            lengths = np.linalg.norm(xyz[:, [0, 0, 1]] - xyz[:, [1, 2, 2]], axis=-1)
            a, b, c = lengths.T
            z = (2 * a - b - c) / np.sqrt(6) + 1j * (b - c) / np.sqrt(2)
            phase = np.unwrap(np.angle(np.r_[z, z[0]]))
            assert (phase[-1] - phase[0]) / (2 * np.pi) == pytest.approx(turns)
            assert lengths.mean() == pytest.approx(bond)
            # Every nonuniform chord lies on the prescribed circle.
            assert np.ptp(np.abs(np.diff(z, append=z[0]))) > 1e-3
            phi = dict(D["CASES"])[bond]
            np.testing.assert_allclose(abs(z - shift * np.exp(1j * phi)), 0.025, atol=1e-13, rtol=0)
            pair.append(np.diff(lengths, axis=0, append=lengths[:1]))
        np.testing.assert_allclose(pair[0], pair[1], atol=1e-13, rtol=0)
        assert np.sqrt(np.mean(np.sum(pair[0] ** 2, axis=1))) == pytest.approx(0.00609312089938)


@pytest.mark.parametrize("source", ["train", "dev10", "dev12", "dev13", "dev14", "dev15"])
def test_permuted_protons_cannot_hide_shape_leakage(monkeypatch, source):
    frozen = D["FROZEN"]
    train, earlier = frozen["D"]["split_geometries"]()
    paths = D["fresh_paths"]()
    prior = {
        "train": train[3],
        "dev10": next(iter(earlier["original"].values()))[3],
        "dev12": next(iter(earlier["new"].values()))[3],
        "dev13": next(iter(frozen["SPARSE"]["fresh_paths"]().values()))[3],
        "dev14": next(iter(frozen["fresh_paths"]().values()))[3],  # Finest mesh only.
        "dev15": paths["displaced-0.874"][3],
    }
    paths["enclosing-0.858"][0] = prior[source][[2, 0, 1]]
    monkeypatch.setitem(D["geometry_split"].__globals__, "fresh_paths", lambda: paths)
    with pytest.raises(ValueError, match="leaked"):
        D["geometry_split"]()


@pytest.mark.parametrize("change", ["winding", "increments", "counts", "geometry"])
def test_path_contract_catches_changes(monkeypatch, change):
    paths = D["fresh_paths"]()
    name = "enclosing-0.858"
    if change == "winding":
        paths[name] = paths[name][::-1]
    elif change == "increments":
        paths[name] = np.roll(paths[name], 1, axis=0)
    elif change == "counts":
        paths[name] = paths[name][1:]
    else:
        # Shift both curves in time, preserving winding and matched increments.
        for key in (name, "displaced-0.858"):
            paths[key] = np.roll(paths[key], 1, axis=0)
    monkeypatch.setitem(D["geometry_split"].__globals__, "fresh_paths", lambda: paths)
    with pytest.raises(ValueError, match=change):
        D["geometry_split"]()
