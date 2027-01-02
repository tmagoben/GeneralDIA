"""Three-coordinate FCI Born-Oppenheimer propagation and coupling controls."""

import os

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
import argparse
import csv
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.interpolate import make_interp_spline

from generaldia.beh2_dynamics import EV
from generaldia.beh2_volume import SineVolume

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
EQ = 1.3164790034
CENTER = (1.365, 0.17, 0.085)
WIDTH = (0.055, 0.105, 0.056)
BOX = ((0.83, 2.27), (-1.08, 1.08), (-0.54, 0.54))


def surface(u, v, a, k=5):
    with np.load(HERE / "data" / "volume.npz") as d:
        x, y, z, e = (d[name] for name in ("u", "v", "a", "energy"))
        if not (np.min(d["gap"]) > 0 and np.max(d["residual"]) < 1e-8):
            raise ValueError("Check sector gap and residual")
    e = np.pad(e, ((0, 0), (len(y) - 1, 0), (len(z) - 1, 0)), mode="reflect")
    coords = (x, np.r_[-y[:0:-1], y], np.r_[-z[:0:-1], z])
    for i, (nodes, pts) in enumerate(zip(coords, (u, v, a), strict=True)):
        if np.min(pts) < nodes[0] or np.max(pts) > nodes[-1]:
            raise ValueError("Extrapolation is disabled")
        e = make_interp_spline(nodes, e, k=k, axis=i)(pts)
    return e


def box(case):
    dims = {"fine": (80, 90, 60), "coarse": (48, 60, 40), "smaller": (56, 60, 40)}.get(
        case, (64, 72, 48)
    )
    limits = ((0.875, 2.135), (-0.9, 0.9), (-0.45, 0.45)) if case == "smaller" else BOX
    u, v, a = [np.linspace(lo, hi, n + 1)[1:-1] for (lo, hi), n in zip(limits, dims, strict=True)]
    if case == "separable":
        e = surface(u, v, [0.0]) + surface([EQ], [0.0], a) - surface([EQ], [0.0], [0.0])
    else:
        e = surface(u, v, a, 3 if case == "cubic" else 5)
    e = (e + e[:, ::-1, :]) * 0.5
    return SineVolume(u, v, a, (e + e[:, :, ::-1]) * 0.5)


def run(case="main"):
    start = monotonic()
    OUT.mkdir(exist_ok=True)
    p = box(case)
    width = (0.038, 0.070, 0.036) if case == "narrow" else WIDTH
    initial = p.gaussian(CENTER if case != "mirror" else (*CENTER[:2], -CENTER[-1]), width)
    state = initial.copy()
    dt = 0.05 if case == "half" else 0.1
    step = p.stepper(dt)
    rows = []
    u, v, a = p.u, p.v, p.a
    wall = np.zeros(p.V.shape, bool)
    for i, x in enumerate((u, v, a)):
        dist = np.minimum(x - x[0], x[-1] - x) + (x[1] - x[0])
        wall.swapaxes(0, i)[dist < 0.09 + 1e-8 if case == "narrow" else dist < 0.09 - 1e-8] = True
    weights = np.empty((201, *p.V.shape), np.float32) if case == "main" else None
    for i in range(201):
        w = abs(state) ** 2
        if weights is not None:
            weights[i] = w
        d = w.sum(axis=(0, 1))
        plus = np.sum(p.plus * w)
        minus = np.sum(p.minus * w)
        stats = dict(
            time_fs=i * 0.2,
            norm=w.sum(),
            energy_eV=p.energy(state) * EV,
            edge=w[wall].sum(),
            u_A=w.sum(axis=(1, 2)) @ u,
            v_A=w.sum(axis=(0, 2)) @ v,
            a_A=d @ a,
            sd_a_A=np.sqrt(d @ (a - d @ a) ** 2),
            plus_A=plus,
            minus_A=minus,
            difference_A=plus - minus,
            rms_difference_A=np.sqrt(np.sum(w * (p.plus - p.minus) ** 2)),
            return_probability=abs(np.vdot(initial, state)) ** 2,
            axial_purity=p.axial_purity(state),
        )
        rows.append(stats)
        if i % 25 == 0:
            print(case, i, stats, round(monotonic() - start, 1), flush=True)
        if i < 200:
            for _ in range(round(0.2 / dt)):
                state = step(state)
    with (OUT / f"{case}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if weights is not None:
        np.savez(
            OUT / "packet.npz",
            time=np.arange(201) * 0.2,
            u=u,
            v=v,
            a=a,
            weights=weights,
            energy_eV=[row["energy_eV"] for row in rows],
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--case",
        default="main",
        choices=[
            "narrow",
            "main",
            "coarse",
            "fine",
            "half",
            "smaller",
            "separable",
            "mirror",
            "cubic",
        ],
    )
    run(cli.parse_args().case)
