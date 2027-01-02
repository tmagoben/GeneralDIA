"""Convergence and physics checks for the BeH2 quantum movie."""

import os

if __name__ == "__main__":
    for var in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
        os.environ[var] = "1"

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from propagate import DATA, OUT, PERIOD, plane, run, surface
from scipy.signal import find_peaks

from generaldia.beh2_dynamics import EV, inverse

CASES = {
    "main": {},
    "small_dt": {"dt": 0.02},
    "fine": {"n": 288},
    "narrow": {"n": 192, "half": 1.44},
    "cubic": {"degree": 3},
    "separable": {"separable": True},
}


def simulate(key):
    run(**CASES[key], name=key, save=(key == "main"))


def read(key):
    return np.genfromtxt(OUT / f"{key}.csv", delimiter=",", names=True)


def compare():
    m = read("main")
    cases = {}
    for key in CASES:
        a = read(key)
        if not (np.isfinite(a.view(float)).all() and len(a) == 501):
            raise ValueError(f"Incomplete record for {key}")
        fields = ("R_A", "b_deg", "sigma_R_A", "sigma_b_deg", "return_probability")
        diff = {k: float(np.max(abs(m[k] - a[k]))) for k in fields}
        cases[key] = dict(
            norm_drift=float(abs(a["norm"] - 1).max()),
            energy_drift_eV=float(abs(a["energy_eV"] - a["energy_eV"][0]).max()),
            parity_drift=float(abs(a["parity"] - np.exp(-2 / 9)).max()),
            edge_mass_max=float(a["edge_mass"].max()),
            difference_from_main=diff,
        )
    p = plane()
    with np.load(OUT / "main_final.npz") as arc:
        z = arc["psi"]
    back = p.stepper(-0.04)
    for _ in range(2000):
        z = back(z)
    rev = float(np.linalg.norm(z - p.gaussian()))
    with np.load(DATA / "original.npz") as original:
        r, b = np.meshgrid(original["R"], np.deg2rad(original["B"]), indexing="ij")
        u, v = inverse(r, b)
        dV = (surface().ev(u, v) - (original["U"] - original["E0"])) * EV
        reference = original["E0"].item()
    probes = np.genfromtxt(DATA / "probes.csv", delimiter=",", names=True)
    u, v = inverse(probes["R_A"], np.deg2rad(probes["b_deg"]))
    errors = (surface().ev(u, v) - (probes["energy_Ha"] - reference)) * EV
    if (
        len(probes) != 117
        or not np.isfinite(probes.view(float)).all()
        or np.max(abs(probes["spin_squared"])) > 1e-7
        or probes["gap_Ha"].min() <= 0
        or np.max(abs(probes["residual_Ha"])) > 1e-7
    ):
        raise ValueError("Invalid independent FCI test solutions")
    with np.load(DATA / "surface.npz") as e:
        info = {
            "geometries": int(e["energy"].size),
            "test_points": len(errors),
            "test_max_error_eV": float(abs(errors).max()),
            "test_rms_error_eV": float(np.sqrt(np.mean(errors**2))),
            "gap_min_Ha": float(e["gap"].min()),
            "residual_max_Ha": float(e["residual"].max()),
            "spin_squared_max": float(abs(e["spin"]).max()),
            "original_max_error_eV": float(abs(dV).max()),
        }

    def points(field, neg=1):
        locations = find_peaks(neg * m[field], distance=20)[0]
        return [[float(m["time_fs"][i]), float(m[field][i])] for i in locations]

    result = {
        "electronic": info,
        "cases": cases,
        "roundtrip_L2": rev,
        "old_window_outside_max": float(1.0 - m["old_window_mass"].min()),
        "old_window_outside_time_fs": float(m["time_fs"][m["old_window_mass"].argmin()]),
        "visible_mass_min": float(m["crop_mass"].min()),
        "time_interval_fs": float(PERIOD),
        "width_peaks": points("sigma_R_A"),
        "bend_minima": points("b_deg", -1),
        "bend_maxima": points("b_deg"),
        "return_peaks": points("return_probability"),
    }
    checks = {
        "electronic": info["original_max_error_eV"] < 1e-6
        and info["test_max_error_eV"] < 1e-6
        and info["residual_max_Ha"] < 1e-7
        and info["spin_squared_max"] < 1e-7,
        "norm": cases["main"]["norm_drift"] < 1e-9,
        "energy": cases["main"]["energy_drift_eV"] < 1e-7,
        "parity": cases["main"]["parity_drift"] < 1e-9,
        "reverse": rev < 1e-9,
        "edges": cases["main"]["edge_mass_max"] < 1e-5,
    }
    for key in ["small_dt", "fine", "narrow", "cubic"]:
        err = cases[key]["difference_from_main"]
        checks[key] = (
            max(err["R_A"], err["sigma_R_A"]) < 1e-4
            and max(err["b_deg"], err["sigma_b_deg"]) < 0.01
            and err["return_probability"] < 0.001
        )
    result["checks"] = checks
    (OUT / "validation.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))
    if not all(checks.values()):
        raise RuntimeError("One or more checks failed. Review the validation report.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Reuse six completed runs and rerun time reversal.",
    )
    args = parser.parse_args()
    if not args.audit_only:
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(simulate, CASES))
    compare()
