"""Screen complete energy windows and replay the boosted BeH2 packet at fixed spacing."""

import os

if __name__ == "__main__":
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from generaldia import CoupledPlane
from generaldia.beh2_dynamics import BOHR, EV

HERE = Path(__file__).resolve().parent
SCRATCH = HERE / "scratch"
DATA = HERE / "results"
PERIOD = 0.025
END = 5.0
COUNT = round(END / PERIOD) + 1


def load(refined):
    with np.load(SCRATCH / ("refined.npz" if refined else "grid.npz")) as f:
        return {k: f[k] for k in f.files}


def launch(box, su, sv):
    """Orient the incoming eigenvector on its support, then launch the dev22 Gaussian."""
    i = np.argmin(abs(box.u - 1.6)) + 1
    j = np.argmin(abs(box.v)) + 1
    s = su[..., 1, 1]
    t = sv[..., 1, 1]
    w = np.ones((len(s) + 1, s.shape[1]))
    w[i, j + 1 :] = np.cumprod(np.sign(t[i, j:]))
    w[i, :j] = np.cumprod(np.sign(t[i, :j][::-1]))[::-1]
    w[i + 1 :] = w[i] * np.cumprod(np.sign(s[i:]), axis=0)
    w[:i] = w[i] * np.cumprod(np.sign(s[:i][::-1]), axis=0)[::-1]
    u = box.u[:, None]
    v = box.v[None, :]
    z = np.zeros(box.shape, complex)
    taper = np.where(u >= 1.82, 0.0, np.cos(np.pi / 2 * np.clip((u - 1.76) / 0.06, 0, 1)) ** 2)
    z[..., 1] = (
        w[1:-1, 1:-1]
        * taper
        * np.exp(
            -0.25 * ((u - 1.6) / 0.04) ** 2
            - 0.25 * ((v - 0.02) / 0.055) ** 2
            + 1j * 18 * (u - 1.6) / BOHR
        )
    )
    return z / np.linalg.norm(z)


def run(d, n, dt=0.025, refined=False):
    t0 = time.monotonic()
    tag = f"k{n}" if dt == PERIOD else f"k{n}_half"
    if refined:
        tag += "_refined"
    u, v, e, su, sv = (d[k] for k in ("u", "v", "e", "su", "sv"))
    su, sv = su[..., :n, :n], sv[..., :n, :n]
    box = CoupledPlane(u, v, e[..., :n, None] * np.eye(n), su, sv)
    z = launch(box, su, sv)
    step = box.stepper(dt)
    stride = round(PERIOD / dt)
    DATA.mkdir(exist_ok=True)
    weights = []
    u, v = box.u[:, None], box.v[None, :]
    du = box.u[1] - box.u[0]
    dv = box.v[1] - box.v[0]
    r = np.hypot(u, v)
    b = 2 * np.rad2deg(np.arctan2(v, u))
    edge = (np.minimum(u - u.min(), u.max() - u) < 0.08 - du / 2) | (
        np.minimum(v - v.min(), v.max() - v) < 0.08 - dv / 2
    )
    with (DATA / f"{tag}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "time_fs",
                "norm",
                "energy_eV",
                "edge",
                "higher",
                "mean_R_A",
                "sd_b_deg",
                *[f"p{k}" for k in range(n)],
            ]
        )
        for i in range(COUNT):
            w = abs(z) ** 2
            q = w.sum(axis=2)
            p = w.sum(axis=(0, 1))
            if n == 3 and dt == PERIOD:
                weights.append(q)
            sd = np.sqrt((q * (b - (q * b).sum() / q.sum()) ** 2).sum() / q.sum())
            writer.writerow(
                [
                    i * PERIOD,
                    p.sum(),
                    EV * box.energy(z),
                    q[edge].sum(),
                    p[3:].sum(),
                    (r * q).sum() / q.sum(),
                    sd,
                    *p,
                ]
            )
            if i % 40 == 0:
                print(
                    tag,
                    i * PERIOD,
                    p[2],
                    p[3:].sum(),
                    time.monotonic() - t0,
                    flush=True,
                )
            if i < COUNT - 1:
                for _ in range(stride):
                    z = step(z)
    if n == 3 and dt == PERIOD:
        np.save(SCRATCH / (tag + "_weights.npy"), weights)


def screen(d, upper, refined=False):
    suffix = "_refined" if refined else ""
    u, v, e, su, sv = (d[k] for k in ("u", "v", "e", "su", "sv"))
    # For each sampled time retain the most probable cells up to 99.99% of the mass.
    # Union over time, then inspect every link incident to at least one such cell.
    w = np.load(SCRATCH / f"k3{suffix}_weights.npy", allow_pickle=False)
    if w.shape != (COUNT, len(u) - 2, len(v) - 2):
        raise ValueError("Bad three-state grid")
    np.testing.assert_allclose(w.sum(axis=(1, 2)), 1, rtol=0, atol=1e-9)
    occupied = np.zeros(e.shape[:2], bool)
    for wi in w:
        descending = np.sort(wi.ravel())[::-1]
        cutoff = descending[np.searchsorted(descending.cumsum(), 0.9999)]
        occupied[1:-1, 1:-1] |= wi >= cutoff
    report = {
        "size": int(occupied.sum()),
        "total": int(occupied.size),
        "residual_max_Ha": float(d["residual"]),
        "windows": {},
    }
    save = {"occupied": occupied, "u": u, "v": v, "e": e, "parity": d["p"]}
    for n in range(3, upper + 1):
        a = np.linalg.svd(su[..., :n, :n], compute_uv=False)[..., -1]
        b = np.linalg.svd(sv[..., :n, :n], compute_uv=False)[..., -1]
        save[f"su{n}"] = a
        save[f"sv{n}"] = b
        minimum = np.ones(occupied.shape)
        for site, raw in [
            (minimum[:-1], a),
            (minimum[1:], a),
            (minimum[:, :-1], b),
            (minimum[:, 1:], b),
        ]:
            np.minimum(site, raw, out=site)
        gap = (e[:, :, n] - e[:, :, n - 1]) * EV

        def mass(mask):
            return float(w[:, mask[1:-1, 1:-1]].sum(axis=1).max())

        def lowest(grid):
            i, j = np.unravel_index(grid.argmin(), grid.shape)
            return [float(u[i]), float(v[j])]

        lparity = np.sum(d["p"][:, :n], axis=1)
        switches = np.where(np.diff(lparity) != 0)[0]
        result = {
            "min_gap_eV": float(gap.min()),
            "gap_location": lowest(gap),
            "occupied_min_gap_eV": float(gap[occupied].min()),
            "min_link_sv": float(minimum.min()),
            "occupied_min_link_sv": float(minimum[occupied].min()),
            "max_mass_touching_sv_below_0.85": mass(minimum < 0.85),
            "max_mass_touching_sv_below_1e-6": mass(minimum < 1e-6),
            "rank_failures": int((a < 1e-6).sum() + (b < 1e-6).sum()),
            "linear_switches": [
                [float(u[i]), float(u[i + 1]), float(a[i, len(v) // 2])] for i in switches
            ],
        }
        report["windows"][n] = result
        print(n, json.dumps(result), flush=True)
    np.savez_compressed(SCRATCH / f"screen{suffix}.npz", **save)
    (DATA / f"screen{suffix}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--windows", type=int, nargs="*", default=[])
    cli.add_argument("--half", action="store_true")
    cli.add_argument("--screen", action="store_true")
    cli.add_argument("--refined", action="store_true")
    args = cli.parse_args()
    data = load(args.refined)
    for num in args.windows:
        run(data, num, dt=0.0125 if args.half else PERIOD, refined=args.refined)
    if args.screen:
        screen(data, 12, args.refined)
