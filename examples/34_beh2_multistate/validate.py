"""Audit all runs and reverse the final state in independently rotated local frames."""

import os

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"

import json

import numpy as np
from run import CASES, HERE, OUT, PERIOD, initial, load

from generaldia.beh2_dynamics import EV
from generaldia.coupled_plane import CoupledPlane


def random_gauge_reverse():
    p, su, sv = load()
    z = initial(p, su, sv)
    end = np.load(OUT / "main_final.npy", allow_pickle=False)
    with np.load(HERE / "data/grid1.npz") as grid:
        u, v, e = (grid[k] for k in ("u", "v", "e"))
    h = e[..., :3, None] * np.eye(3)
    q = np.linalg.qr(np.random.default_rng(22).normal(size=h.shape))[0]
    q[::2, 1::2, :, 1] *= -1
    t = q.swapaxes(-1, -2)
    rotated = CoupledPlane(u, v, t @ h @ q, t[:-1] @ su @ q[1:], t[:, :-1] @ sv @ q[:, 1:])
    r = t[1:-1, 1:-1]
    y = (r @ end[..., None])[..., 0]
    change = abs(rotated.energy(y) - p.energy(end)) * EV
    step = rotated.stepper(-0.025)
    for _ in range(200):
        y = step(y)
    return float(np.linalg.norm(y - (r @ z[..., None])[..., 0])), float(change)


def audit():
    results = {}
    for key, options in CASES.items():
        a = np.genfromtxt(OUT / f"{key}.csv", names=True, delimiter=",")
        expected = round(options.get("end", 5.0) / PERIOD) + 1
        np.testing.assert_allclose(a["time_fs"], PERIOD * np.arange(expected), atol=1e-12, rtol=0)
        for name in ["norm", "p0", "p1", "p2", "edge_mass", "energy_eV"]:
            if not np.isfinite(a[name]).all():
                raise ValueError("Non-finite records")
        np.testing.assert_allclose(a["norm"], a["p0"] + a["p1"] + a["p2"], atol=1e-12, rtol=0)
        if min(a["p0"].min(), a["p1"].min(), a["p2"].min()) < 0:
            raise ValueError("Negative mass")
        er = abs(a["energy_eV"] - a["energy_eV"][0]).max()
        results[key] = {
            "samples": len(a),
            "norm_error": float(abs(a["norm"] - 1).max()),
            "energy_drift_eV": float(er),
            "initial_energy_eV": float(a["energy_eV"][0]),
            "max_edge": float(a["edge_mass"].max()),
            "peak_upper": float(a["p2"].max()),
            "time_peak_fs": float(a["time_fs"][np.argmax(a["p2"])]),
            "final_populations": [float(a[k][-1]) for k in ("p0", "p1", "p2")],
        }
        if key == "main":
            primary = a
        elif key in ("half_dt", "coarse", "smaller", "pair_only", "no_metric"):
            results[key]["max_population_difference"] = max(
                float(np.max(abs(a[k] - primary[k]))) for k in ("p0", "p1", "p2")
            )
        elif key == "ground":
            results[key]["max_excited"] = float((a["p1"] + a["p2"]).max())
        if key in ("main", "offset", "matched_offset"):
            results[key]["final_branch_stats"] = {
                "mean_R_A": [float(a[f"R{k}_A"][-1]) for k in (1, 2)],
                "bend_sd_deg": [float(a[f"sd_b{k}_deg"][-1]) for k in (1, 2)],
                "fraction_abs_b_over_10": [
                    float(a[f"p{k}_wings"][-1] / a[f"p{k}"][-1]) for k in (1, 2)
                ],
                "density_overlap": float(a["branch_overlap"][-1]),
            }
    with np.load(HERE / "data/grid1.npz") as grid:
        e = grid["e"]
        g = {
            "unique_geometries": len(e) * (e.shape[1] // 2 + 1),
            "residual_Ha": float(grid["residual_max"]),
            "min_link_sv": min(
                float(np.linalg.svd(grid[k], compute_uv=False).min()) for k in ("su", "sv")
            ),
            "min_next_gap_eV": float(np.min(e[..., 3] - e[..., 2]) * EV),
        }
    with np.load(OUT / "main.npz") as history:
        density = history["density"]
        np.testing.assert_allclose(history["time"], primary["time_fs"], atol=1e-12, rtol=0)
        if not np.all(density >= 0):
            raise ValueError("Invalid densities")
        np.testing.assert_allclose(
            density.sum(axis=(2, 3)),
            np.stack([primary[k] for k in ("p0", "p1", "p2")], 1),
            atol=1e-10,
            rtol=0,
        )
        np.testing.assert_allclose(
            density[-1],
            np.moveaxis(abs(np.load(OUT / "main_final.npy")) ** 2, 2, 0),
            atol=1e-14,
            rtol=0,
        )
    del density
    error, change = random_gauge_reverse()
    checks = {
        "electronic": g["residual_Ha"] < 1.0e-8
        and g["min_link_sv"] > 0.95
        and g["min_next_gap_eV"] > 0.025,
        "norm": max(x["norm_error"] for x in results.values()) < 1.0e-9,
        "energy": max(x["energy_drift_eV"] for x in results.values()) < 1.0e-6,
        "main_edge": results["main"]["max_edge"] < 1.0e-5,
        "time_step": results["half_dt"]["max_population_difference"] < 1.0e-6,
        "space": results["coarse"]["max_population_difference"] < 0.003,
        "box": results["smaller"]["max_population_difference"] < 1.0e-5,
        "gauge_reversal": error < 1.0e-9 and change < 1.0e-9,
        "uncoupled": results["uncoupled"]["peak_upper"] < 1.0e-12,
        "matched_energy": abs(
            results["matched_offset"]["initial_energy_eV"] - results["main"]["initial_energy_eV"]
        )
        < 1e-8,
    }
    report = {
        "grid": g,
        "runs": results,
        "gauge_reverse_l2": error,
        "gauge_energy_diff_eV": change,
        "checks": checks,
    }
    text = json.dumps(report, allow_nan=False, indent=2)
    print(text)
    (OUT / "validation.json").write_text(text + "\n", encoding="utf-8")
    if not all(checks.values()):
        raise RuntimeError("Validation failed. See validation.json.")


if __name__ == "__main__":
    audit()
