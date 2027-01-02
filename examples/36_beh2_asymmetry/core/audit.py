"""Check the local-grid phase comparison, exact sine modes, and launch matching."""

import argparse
import json
from pathlib import Path

import numpy as np
from refine import AUTIME, BOHR, CI, EV, HERE, MU, MV, grid, propagator


def dense():
    """Compare the phase-cut Chebyshev action against a small dense eigensystem."""
    rng = np.random.default_rng(412)
    h = 0.007
    u = CI + (np.arange(8) - 3.5) * h
    v = (np.arange(6) - 2.5) * h
    z = rng.normal(size=(len(u), len(v))) + 1j * rng.normal(size=(len(u), len(v)))
    z /= np.linalg.norm(z)
    potential = 0.5 + rng.uniform(size=z.shape)

    def kinetic(n, mass):
        i = np.arange(1, n + 1)
        basis = np.sin(np.pi * np.outer(i, i) / (n + 1)) * np.sqrt(2 / (n + 1))
        k = i * np.pi * BOHR / ((n + 1) * h)
        return (basis * (k * k / (2 * mass))) @ basis.T

    a = np.kron(kinetic(len(u), MU), np.eye(len(v)))
    b = np.kron(np.eye(len(u)), kinetic(len(v), MV))
    errors = []
    interval = 0.8
    for berry in [False, True]:
        gauge = np.ones_like(potential)
        if berry:
            gauge[4:, 3:] = -1
        g = np.diag(gauge.ravel())
        mat = a + g @ b @ g + np.diag(potential.ravel())
        e, r = np.linalg.eigh(mat)
        energy, advance, _ = propagator(u, v, potential, h, berry, interval)
        final = r @ (np.exp(-1j * interval * e / AUTIME) * (r.T @ z.ravel()))
        np.testing.assert_allclose(
            energy(z), EV * np.vdot(z.ravel(), mat @ z.ravel()), rtol=0, atol=1e-10
        )
        err = float(np.linalg.norm(final - advance(z).ravel()))
        if err >= 1e-10:
            raise ValueError("Check polynomial time propagation")
        errors.append(err)
    return max(errors)


def audit(folder, data=None):
    old = np.genfromtxt(
        HERE / "data" / "dev23.csv", delimiter=",", names=True, dtype=None, encoding="utf8"
    )
    report = {"dense_l2_error": dense()}
    max_norm = 0.0
    max_edge = 0.0
    max_drift = 0.0
    contrasts = {}
    obs = {}
    for d, r, shift in [
        (2, 12, False),
        (3, 12, False),
        (4, 12, False),
        (3, 8, False),
        (3, 12, True),
    ]:
        suffix = "_shift" if shift else ""
        runs = {}
        for flavor in ["berry", "positive"]:
            stem = f"{flavor}{d}_{r}{suffix}"
            raw = np.genfromtxt(folder / f"{stem}.csv", names=True, delimiter=",")
            info = json.loads((folder / f"{stem}.json").read_text())
            for name in raw.dtype.names:
                if not np.isfinite(raw[name]).all():
                    raise ValueError(f"{stem} nonfinite")
            np.testing.assert_allclose(
                raw["time_fs"], np.linspace(0, 3, info["chunks"] + 1), atol=1e-12, rtol=0
            )
            if not np.all((raw["strip"] >= 0) & (raw["strip"] <= raw["band"]) & (raw["band"] < 1)):
                raise ValueError(stem)
            max_norm = max(max_norm, float(abs(raw["norm"] - 1).max()))
            max_edge = max(max_edge, float(raw["edge"].max()))
            max_drift = max(max_drift, float(np.ptp(raw["energy_eV"])))
            if info["grid_A"] != 0.02 / d or info["chunks"] != 3:
                raise ValueError(f"Check times and grid of {stem}")
            if raw["band"][0] != 0 or not np.all((raw["edge"] >= 0) & (raw["core"] >= 0)):
                raise ValueError(f"Invalid detector probabilities in {stem}")
            if d > 2:
                if info["min_core_link"] < 0.4 or info["outer_sample_count"] != 84:
                    raise ValueError(stem)
                if info["max_potential_error_eV"] > 2e-6 or info["max_metric_error_eV"] > 2e-4:
                    raise ValueError(stem)
            if data is not None:
                _, _, _, metric, check = grid(data, d, r / 100, shift)
                np.testing.assert_allclose(
                    metric.max() * EV, info["metric_max_eV"], atol=1.0e-9, rtol=0
                )
                for k, x in check.items():
                    np.testing.assert_allclose(x, info[k], atol=1e-9, rtol=0)
            if d == 2:
                ref = old[old["label"] == flavor + "1_half"]
                np.testing.assert_allclose(ref["time_fs"], raw["time_fs"], atol=1e-13, rtol=0)
                delta = float(abs(ref["strip"] - raw["strip"]).max())
                report[flavor + "_dev23_max_strip_diff"] = delta
                if delta > 3e-5:
                    raise ValueError("Mismatch vs dev23")
            runs[flavor] = raw
            obs[stem] = {
                "strip": float(raw["strip"][-1]),
                "band": float(raw["band"][-1]),
                "conditional_strip": float(raw["strip"][-1] / raw["band"][-1]),
            }
        np.testing.assert_allclose(
            runs["berry"]["energy_eV"][0], runs["positive"]["energy_eV"][0], atol=1e-10, rtol=0
        )
        contrasts[f"{d}_{r}{suffix}"] = float(
            runs["positive"]["strip"][-1] - runs["berry"]["strip"][-1]
        )
    report.update(
        max_norm_err=max_norm,
        max_edge=max_edge,
        max_energy_range_eV=max_drift,
        obs=obs,
        contrast=contrasts,
    )
    if max_norm > 1e-9 or max_edge >= 1e-5 or max_drift > 1e-8:
        raise ValueError("Review norm, wall or energy diagnostics")
    report["patch_delta"] = abs(contrasts["3_8"] - contrasts["3_12"])
    report["shift_delta"] = abs(contrasts["3_12_shift"] - contrasts["3_12"])
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=HERE / "results")
    cli.add_argument("--data", type=Path, help="Optionally recheck source grids")
    args = cli.parse_args()
    print(json.dumps(audit(args.folder, args.data), indent=2, allow_nan=False))
