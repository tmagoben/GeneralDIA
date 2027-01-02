"""Launch sensitivity in the dev22 three-singlet BeH2 model.

The base directory contains run.py and data/grid2.npz. A copy of the
three dev22 fine-grid population traces supports matching after extraction.
"""

import os

if __name__ == "__main__":
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"

import argparse
import csv
import importlib.util
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
DT = 0.025
COUNT = 201
OFFSETS = (0.0, 0.02, 0.06, 0.10, 0.14, 0.18)
P0 = 18.0
WIDTH = 0.055
CASES = {
    **{f"fixed_{round(100 * v):02d}": ("fixed", v, P0, WIDTH) for v in OFFSETS},
    **{f"matched_{round(100 * v):02d}": ("matched", v, None, WIDTH) for v in OFFSETS if v != 0.02},
    "mirror": ("mirror", -0.10, P0, WIDTH),
    "slow": ("momentum", 0.02, 16.0, WIDTH),
    "fast": ("momentum", 0.02, 20.0, WIDTH),
    "narrow": ("width", 0.02, P0, 0.045),
    "wide": ("width", 0.02, P0, 0.065),
}


def module(base):
    sys.path.insert(0, str(base))
    try:
        spec = importlib.util.spec_from_file_location("dev22_sweep_base", base / "run.py")
        model = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(model)
    finally:
        sys.path.pop(0)
    return model


def prepare(base):
    global MODEL, BOX, SU, SV, STEP, TARGET
    MODEL = module(base)
    BOX, SU, SV = MODEL.load(stride=2)
    STEP = BOX.stepper(DT, order=4)
    TARGET = MODEL.EV * BOX.energy(
        MODEL.initial(BOX, SU, SV, root=1, offset=0.02, momentum=P0, width=WIDTH)
    )


def propagate(key):
    group, v, p, width = CASES[key]

    def packet(k):
        return MODEL.initial(BOX, SU, SV, root=1, offset=v, momentum=k, width=width)

    if p is None:
        p = brentq(lambda k: MODEL.EV * BOX.energy(packet(k)) - TARGET, 12.0, 24.0, xtol=1e-12)
    z = packet(p)
    d = abs(z[..., 1]) ** 2
    u0 = (BOX.u[:, None] * d).sum()
    v0 = (BOX.v[None, :] * d).sum()
    sigma = np.sqrt(((BOX.v[None, :] - v0) ** 2 * d).sum())
    if abs(u0 - 1.6) > 2e-6 or abs(v0 - v) > 1e-11 or abs(sigma - width) > 1e-11:
        raise ValueError(f"Unexpected launch location or width for {key}")
    rows = []
    for i in range(COUNT):
        m = MODEL.stats(BOX, z, i * DT)
        rows.append(
            {
                k: m[k]
                for k in [
                    "time_fs",
                    "norm",
                    "energy_eV",
                    "edge_mass",
                    "p0",
                    "p1",
                    "p2",
                    "R1_A",
                    "R2_A",
                    "b1_deg",
                    "b2_deg",
                ]
            }
        )
        if i + 1 < COUNT:
            z = STEP(z)
    launch = dict(
        case=key,
        group=group,
        v0_A=v,
        p_u_au=p,
        sigma_v_A=width,
        actual_u_A=u0,
        actual_v_A=v0,
        actual_sigma_v_A=sigma,
    )
    return launch, rows


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def run(base, out, workers):
    t = monotonic()
    with ProcessPoolExecutor(workers, initializer=prepare, initargs=(base,)) as pool:
        launches = []
        times = []
        for launch, rows in pool.map(propagate, CASES):
            launches.append(launch)
            times.extend([dict(case=launch["case"], **row) for row in rows])
            print(
                launch["case"],
                round(monotonic() - t, 1),
                round(max(m["p2"] for m in rows), 5),
                max(m["edge_mass"] for m in rows),
                flush=True,
            )
    write_csv(out / "launches.csv", launches)
    write_csv(out / "traces.csv", times)


def audit(out):
    """Recalculate all summary quantities from the archived trajectories."""
    times = np.genfromtxt(
        out / "traces.csv", delimiter=",", names=True, dtype=None, encoding="utf-8"
    )
    launch = np.genfromtxt(
        out / "launches.csv", delimiter=",", names=True, dtype=None, encoding="utf-8"
    )
    if list(launch["case"]) != list(CASES) or len(times) != COUNT * len(CASES):
        raise ValueError("Incomplete launch table")
    keys = {row["case"]: times[times["case"] == row["case"]] for row in launch}
    target = keys["fixed_02"]["energy_eV"][0]
    summary = []
    for lab in launch:
        key = lab["case"]
        group, v, p, width = CASES[key]
        if group != lab["group"] or not np.allclose(
            [lab["v0_A"], lab["sigma_v_A"]], [v, width], rtol=0, atol=1e-12
        ):
            raise ValueError(f"Unexpected launch for {key}")
        np.testing.assert_allclose(
            [lab["actual_v_A"], lab["actual_sigma_v_A"]], [v, width], rtol=0, atol=1e-11
        )
        np.testing.assert_allclose(lab["actual_u_A"], 1.6, rtol=0, atol=2e-6)
        if p is not None:
            np.testing.assert_allclose(lab["p_u_au"], p, rtol=0, atol=1e-12)
        if not 12 <= lab["p_u_au"] <= 24:
            raise ValueError("Unexpected momentum")
        a = keys[key]
        np.testing.assert_allclose(a["time_fs"], DT * np.arange(COUNT), rtol=0, atol=1e-12)
        np.testing.assert_allclose(a["p0"] + a["p1"] + a["p2"], a["norm"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            [a[k][0] for k in ("p0", "p1", "p2")], [0, 1, 0], rtol=0, atol=1e-11
        )
        for k in ["edge_mass", "p0", "p1", "p2", "energy_eV", "norm"]:
            if not (np.isfinite(a[k]).all() and np.min(a[k]) >= 0):
                raise ValueError(f"Invalid {key} {k}")
        peak = int(a["p2"].argmax())
        hits = a["time_fs"][a["edge_mass"] >= 1e-5]
        summary.append(
            dict(
                case=key,
                group=group,
                v0_A=v,
                p_u_au=lab["p_u_au"],
                sigma_v_A=width,
                initial_energy_eV=a["energy_eV"][0],
                initial_energy_minus_target_eV=a["energy_eV"][0] - target,
                peak_upper=a["p2"][peak],
                peak_time_fs=a["time_fs"][peak],
                final_upper=a["p2"][-1],
                final_lower=a["p1"][-1],
                final_ground=a["p0"][-1],
                mean_R1_5fs_A=a["R1_A"][-1],
                mean_R2_5fs_A=a["R2_A"][-1],
                mean_b1_5fs_deg=a["b1_deg"][-1],
                mean_b2_5fs_deg=a["b2_deg"][-1],
                max_norm_error=abs(a["norm"] - 1).max(),
                max_energy_drift_eV=abs(a["energy_eV"] - a["energy_eV"][0]).max(),
                max_edge_mass=a["edge_mass"].max(),
                max_edge_through_peak=a["edge_mass"][: peak + 1].max(),
                max_edge_through_4fs=a["edge_mass"][a["time_fs"] <= 4].max(),
                first_edge_flag_fs=hits[0] if len(hits) else None,
                edge_below_1e_5=a["edge_mass"].max() < 1e-5,
            )
        )
    write_csv(out / "summary.csv", summary)
    fine = np.genfromtxt(HERE / "dev22_fine.csv", delimiter=",", names=True)
    np.testing.assert_allclose(fine["time_fs"], DT * np.arange(COUNT), rtol=0, atol=1e-12)
    comparison = {}
    for name, key in [
        ("main", "fixed_02"),
        ("offset", "fixed_14"),
        ("matched_offset", "matched_14"),
    ]:
        coarse = keys[key]["p2"]
        if not np.isfinite(fine[name]).all():
            raise ValueError("Invalid dev22 reference")
        comparison[name] = dict(
            sweep_case=key,
            max_upper_difference=abs(coarse - fine[name]).max(),
            fine_peak=fine[name].max(),
            fine_final=fine[name][-1],
            peak_difference=coarse.max() - fine[name].max(),
            final_difference=coarse[-1] - fine[name][-1],
            peak_time_difference_fs=DT * (int(coarse.argmax()) - int(fine[name].argmax())),
        )
    matched = [d for d in summary if d["group"] == "matched" or d["case"] == "fixed_02"]
    a, b = keys["fixed_10"], keys["mirror"]
    max_pop = max(abs(a[k] - b[k]).max() for k in ["p0", "p1", "p2"])

    def mirror_mean(prefix, sgn):
        # Suppress conditional moments before 1 ppm of the corresponding state.
        vals = []
        for i in ["1", "2"]:
            field = f"{prefix}{i}_" + ("deg" if prefix == "b" else "A")
            eligible = np.minimum(a["p" + i], b["p" + i]) > 1e-6
            vals.append(abs(a[field][eligible] - sgn * b[field][eligible]).max())
        return max(vals)

    max_b = mirror_mean("b", -1)
    max_r = mirror_mean("R", 1)
    match = max(
        abs(d["initial_energy_minus_target_eV"]) for d in summary if d["group"] == "matched"
    )
    metrics = dict(
        launch_count=len(CASES),
        dt_fs=DT,
        grid_A=0.02,
        shared_fixed_and_matched_reference="fixed_02",
        matched_energy_eV=target,
        max_matching_error_eV=match,
        max_norm_error=max(d["max_norm_error"] for d in summary),
        max_energy_drift_eV=max(d["max_energy_drift_eV"] for d in summary),
        max_matched_edge_mass=max(d["max_edge_mass"] for d in matched),
        max_edge_through_peak=max(d["max_edge_through_peak"] for d in summary),
        max_edge_through_4fs=max(d["max_edge_through_4fs"] for d in summary),
        max_initial_u_error_A=max(abs(launch["actual_u_A"] - 1.6)),
        max_initial_v_error_A=max(abs(launch["actual_v_A"] - launch["v0_A"])),
        max_initial_sigma_v_error_A=max(abs(launch["actual_sigma_v_A"] - launch["sigma_v_A"])),
        all_below_edge_threshold_5fs=all(d["edge_below_1e_5"] for d in summary),
        max_edge_mass=max(d["max_edge_mass"] for d in summary),
        edge_flags=[str(d["case"]) for d in summary if not d["edge_below_1e_5"]],
        mirror_max_population_difference=max_pop,
        mirror_max_reflected_mean_bend_error_deg=max_b,
        mirror_max_mean_R_difference_A=max_r,
        dev22_fine_checks=comparison,
    )
    checks = dict(
        matching=match < 1e-9,
        norm=metrics["max_norm_error"] < 1e-9,
        energy=metrics["max_energy_drift_eV"] < 1e-6,
        mirror=max_pop < 1e-9 and max_r < 1e-9 and max_b < 1e-8,
        grid_pairs=max(r["max_upper_difference"] for r in comparison.values()) < 0.003,
        edge_to_peak=metrics["max_edge_through_peak"] < 1e-5,
        edge_through_4fs=metrics["max_edge_through_4fs"] < 1e-5,
        matched_edge_through_5fs=metrics["max_matched_edge_mass"] < 1e-5,
    )
    metrics["checks"] = {k: bool(v) for k, v in checks.items()}
    report = json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    (out / "checks.json").write_text(report, encoding="utf-8")
    print(report)
    if metrics["edge_flags"]:
        print("Warning: 5 fs edge screen failed for", ", ".join(metrics["edge_flags"]))
    if not all(checks.values()):
        raise ValueError("Review failed checks before interpreting the sweep")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, help="Path to dev22 run.py and data/ directory")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if not args.audit_only:
        if not args.base:
            parser.error("Supply --base DIR or --audit-only")
        args.out.mkdir(exist_ok=True, parents=True)
        run(args.base.resolve(), args.out, args.workers)
    audit(args.out)
