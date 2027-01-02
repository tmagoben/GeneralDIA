"""Recheck wall-sensitive cases and the energy-matched endpoint."""

import os

if __name__ == "__main__":
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from sweep import CASES, COUNT, DT, HERE, P0, WIDTH, module, write_csv

TASKS = (
    ("fixed_00", 1, False),
    ("matched_00", 1, False),
    ("fixed_18", 1, False),
    ("slow", 1, False),
    ("matched_18", 1, False),
    ("fixed_18", 2, True),
    ("slow", 2, True),
)


def redo(task):
    base, key, stride, smaller = task
    model = module(base)
    plane, su, sv = model.load(stride=stride, shrink=smaller)
    _, v, p, width = CASES[key]

    def packet(k):
        return model.initial(plane, su, sv, root=1, offset=v, momentum=k, width=width)

    if p is None:
        ref = model.initial(plane, su, sv, root=1, offset=0.02, momentum=P0, width=WIDTH)
        target = plane.energy(ref)
        p = brentq(lambda k: plane.energy(packet(k)) - target, 12.0, 24.0, xtol=1e-12)
    z = packet(p)
    step = plane.stepper(DT, order=4)
    rows = []
    for i in range(COUNT):
        q = model.stats(plane, z, i * DT)
        rows.append(
            dict(
                case=key,
                grid_A=stride * 0.01,
                geometry="reduced" if smaller else "full",
                p_u_au=p,
                **{
                    s: q[s] for s in ("time_fs", "p0", "p1", "p2", "norm", "energy_eV", "edge_mass")
                },
            )
        )
        if i + 1 < COUNT:
            z = step(z)
    return rows


def audit(out):
    def read(stem):
        return np.genfromtxt(
            out / (stem + ".csv"), delimiter=",", names=True, dtype=None, encoding="utf-8"
        )

    raw = read("sensitivity")
    ref = read("traces")
    report = []
    if len(raw) != COUNT * len(TASKS):
        raise ValueError("Invalid number of sensitivity samples")
    for key, stride, small in TASKS:
        geometry = "reduced" if small else "full"
        a = raw[(raw["case"] == key) & (raw["geometry"] == geometry)]
        b = ref[ref["case"] == key]
        for t in (a, b):
            np.testing.assert_allclose(t["time_fs"], DT * np.arange(COUNT), rtol=0, atol=1e-12)
            np.testing.assert_allclose(t["norm"], 1, rtol=0, atol=1e-9)
            np.testing.assert_allclose(t["energy_eV"], t["energy_eV"][0], rtol=0, atol=1e-6)
            np.testing.assert_allclose(t["p0"] + t["p1"] + t["p2"], t["norm"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(a["grid_A"], stride * 0.01)
        if CASES[key][2] is not None:
            np.testing.assert_allclose(a["p_u_au"], CASES[key][2])
        else:
            np.testing.assert_allclose(a["energy_eV"][0], 11.728317026611263, rtol=0, atol=1e-9)
        j = np.argmax(a["p2"])
        report.append(
            dict(
                case=key,
                geometry=geometry,
                grid_A=stride * 0.01,
                peak_upper=a["p2"][j],
                final_upper=a["p2"][-1],
                peak_difference_vs_full_coarse=a["p2"][j] - b["p2"].max(),
                final_difference_vs_full_coarse=a["p2"][-1] - b["p2"][-1],
                max_upper_difference_vs_full_coarse=np.max(np.abs(a["p2"] - b["p2"])),
                max_edge_through_peak=a["edge_mass"][: j + 1].max(),
                max_edge_mass=a["edge_mass"].max(),
                edge_below_1e_5=bool(a["edge_mass"].max() < 1e-5),
                max_norm_error=max(abs(a["norm"] - 1)),
                max_energy_drift_eV=max(abs(a["energy_eV"] - a["energy_eV"][0])),
            )
        )
    result = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (out / "sensitivity.json").write_text(result, encoding="utf-8")
    print(result)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path)
    cli.add_argument("--audit-only", action="store_true")
    cli.add_argument("--workers", type=int, default=1, choices=(1, 2))
    cli.add_argument("--out", type=Path, default=HERE / "results")
    args = cli.parse_args()
    if args.audit_only:
        return audit(args.out)
    if args.base is None:
        cli.error("Supply --base DIR or --audit-only")
    args.out.mkdir(exist_ok=True, parents=True)
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for batch in pool.map(redo, [(args.base.resolve(), *task) for task in TASKS]):
            rows.extend(batch)
            print(batch[-1], flush=True)
    write_csv(args.out / "sensitivity.csv", rows)
    audit(args.out)


if __name__ == "__main__":
    main()
