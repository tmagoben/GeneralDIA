"""Check the dev24 matched-energy data and summarize phase controls using NumPy."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from prepare import ANGLES, CASES, HERE, PERIOD, TARGET, key, write

TIME = np.arange(201) * PERIOD
EDGE = 1e-5


def check(x, y, tol):
    np.testing.assert_allclose(x, y, atol=tol, rtol=0, equal_nan=False)


def largest(x):
    return float(np.max(np.abs(x)))


def read(path):
    a = np.genfromtxt(path, delimiter=",", names=True)
    check(a["time_fs"], TIME, 1e-12)
    if any(not np.isfinite(a[k]).all() for k in a.dtype.names):
        raise ValueError(f"Nonfinite record in {path}")
    return a


def verify_launch(row, a, case):
    stride, angle, steps = case
    if row["phase_deg"] != ("" if angle is None else str(angle)):
        raise ValueError("Unexpected phase")
    m = {k: float(v) for k, v in row.items() if k not in ("case", "phase_deg")}
    if not np.isfinite(list(m.values())).all() or not (16.0 < m["momentum_au"] < 20.0):
        raise ValueError("Check launch metadata")
    check(m["mesh_A"], 0.01 * stride, 1e-12)
    check(m["dt_fs"], PERIOD / steps, 1e-12)
    s = m["overlap"]
    check(s, 0.03917684398136, 1e-10)
    c = 0.0 if angle is None else np.cos(np.deg2rad(angle))
    w = 0.5 * (1 + s) * (1 + c) / (1 + s * c)
    check(m["weight_plus"], w, 1e-12)
    ep = w * m["energy_plus_eV"] + (1 - w) * m["energy_minus_eV"]
    check(
        [ep, m["energy_projected_eV"], m["energy_direct_eV"], a["energy_eV"][0]],
        TARGET,
        1e-10,
    )
    if m["sigma_eV"] <= 0.0:
        raise ValueError("Invalid energy spread")
    if angle in (90, -90, None):
        check(m["launch_tv_vs_mix"], 0.0, 1e-12)
    return m


def verify_trace(a, angle):
    check(a["p0"] + a["p1"] + a["p2"], a["norm"], 1e-12)
    check(a["norm"], 1.0, 1e-8)
    check(a["p1"][0], 1.0, 1e-12)
    check(a["energy_eV"], a["energy_eV"][0], 1e-6)
    if any(
        a[k].min() < 0
        for k in ["p0", "p1", "p2", "edge_mass", "lower_axis_Ainv", "upper_axis_Ainv"]
    ):
        raise ValueError("Negative mass")
    if np.any(abs(a["p2_side_difference"]) > a["p2"] + 1e-12):
        raise ValueError("Upper asymmetry")
    if angle in (0, 180, None):
        check(a["side_difference"], 0, 1e-10)
        check(a["mean_v_A"], 0, 1e-10)
    if angle in (0, 180):
        node = "lower_axis_Ainv" if angle == 0 else "upper_axis_Ainv"
        check(a[node], 0.0, 1e-12)
    peak = int(np.argmax(a["p2"]))
    bad = np.where(a["edge_mass"] >= EDGE)[0]
    if len(bad) and bad[0] <= max(peak, 160):
        raise ValueError("Boundary reached by peak or 4 fs")
    return dict(
        peak_p2=a["p2"][peak],
        peak_fs=TIME[peak],
        p2_4fs=a["p2"][160],
        p2_5fs=a["p2"][-1],
        mean_v_A_5fs=a["mean_v_A"][-1],
        side_difference_5fs=a["side_difference"][-1],
        p2_side_difference_5fs=a["p2_side_difference"][-1],
        max_norm_error=largest(a["norm"] - 1),
        max_energy_drift_eV=largest(a["energy_eV"] - a["energy_eV"][0]),
        initial_energy_error_eV=abs(a["energy_eV"][0] - TARGET),
        max_edge=a["edge_mass"].max(),
        max_edge_4fs=a["edge_mass"][:161].max(),
        first_warning_fs=TIME[bad[0]] if len(bad) else None,
    )


def audit(folder):
    with (folder / "launches.csv").open(encoding="utf-8") as f:
        launches = list(csv.DictReader(f))
    if [r["case"] for r in launches] != [key(t) for t in CASES]:
        raise ValueError("Missing or duplicate launch")
    records = {}
    metadata = {}
    summary = []
    for row, case in zip(launches, CASES, strict=True):
        a = read(folder / (row["case"] + ".csv"))
        records[case] = a
        m = verify_launch(row, a, case)
        metadata[case] = m
        summary.append(
            dict(
                case=row["case"],
                momentum_au=m["momentum_au"],
                sigma_eV=m["sigma_eV"],
                **verify_trace(a, case[1]),
            )
        )
    warnings = [r["case"] for r in summary if r["first_warning_fs"] is not None]
    if any(k.startswith("grid1") for k in warnings):
        raise ValueError("Fine grid warning at 5 fs")
    fixed = read(HERE / "dev23_fixed.csv")
    check(fixed["mixture_p2"], records[1, None, 1]["p2"], 1e-9)
    check(fixed["initial_overlap"], metadata[1, None, 1]["overlap"], 1e-12)
    errors = []
    for grid in (1, 2):
        pos, neg, mix = (records[grid, k, 1] for k in (90, -90, None))
        for k in ("sigma_eV", "momentum_au"):
            check(
                [metadata[grid, a, 1][k] for a in (90, -90)],
                metadata[grid, None, 1][k],
                1e-10,
            )
        for k in ("p0", "p1", "p2", "edge_mass", "lower_axis_Ainv", "upper_axis_Ainv"):
            errors.extend(largest(d[k] - mix[k]) for d in (pos, neg))
        for k in ("mean_v_A", "side_difference", "p2_side_difference"):
            errors.append(largest(pos[k] + neg[k]))
    check(errors, 0, 1e-9)
    panels = []
    for angle in (90, -90):
        with np.load(folder / f"grid1_phi{angle}.npz") as f:
            u, v, rho = f["u"], f["v"], f["upper_density"].astype(float)
        check(np.diff(v), 0.01, 1e-12)
        check(np.diff(u), 0.01, 1e-12)
        if rho.shape != (len(u), len(v)) or not np.all(np.isfinite(rho) & (rho >= 0)):
            raise ValueError("Invalid upper density")
        panels.append(rho)
        final = records[1, angle, 1][-1]
        side = rho[:, v > 1e-8].sum() - rho[:, v < -1e-8].sum()
        check([rho.sum() * 1e-4, side * 1e-4], [final["p2"], final["p2_side_difference"]], 1e-8)
    map_l1 = abs(panels[0] - panels[1][:, ::-1]).sum() * 1e-4
    check(map_l1, 0.0, 1e-8)
    convergence = {}
    for angle in ANGLES:
        a = records[1, angle, 1]
        b = records[2, angle, 1]
        result = dict(
            max_p2_grid=largest(a["p2"] - b["p2"]),
            max_mean_v_A_grid=largest(a["mean_v_A"] - b["mean_v_A"]),
            max_side_grid=largest(a["side_difference"] - b["side_difference"]),
        )
        if angle in (0, 180):
            c = records[2, angle, 2]
            result["max_p2_half_step"] = largest(c["p2"] - b["p2"])
            check(result["max_p2_half_step"], 0, 1e-7)
        convergence[str(angle) if angle is not None else "mix"] = result

    def maximum(k):
        return max(r[k] for r in summary)

    report = dict(
        target_eV=TARGET,
        launches=len(summary),
        max_energy_mismatch_eV=maximum("initial_energy_error_eV"),
        max_energy_drift_eV=maximum("max_energy_drift_eV"),
        max_norm_error=maximum("max_norm_error"),
        max_edge_through_4fs=maximum("max_edge_4fs"),
        edge_warnings=warnings,
        max_reflection_error=max(errors),
        mirrored_density_l1=map_l1,
        fixed_spread_5fs=fixed["inphase_p2"][-1] - fixed["antiphase_p2"][-1],
        matched_spread_5fs=records[1, 0, 1]["p2"][-1] - records[1, 180, 1]["p2"][-1],
        sensitivity=convergence,
    )
    return summary, report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=HERE / "results")
    cli.add_argument("--save", action="store_true", help="Write summary.csv and checks.json")
    args = cli.parse_args()
    rows, checks = audit(args.folder)
    text = json.dumps(checks, indent=2, allow_nan=False)
    print(text)
    if args.save:
        write(args.folder / "summary.csv", rows)
        (args.folder / "checks.json").write_text(text + "\n", encoding="utf-8")
