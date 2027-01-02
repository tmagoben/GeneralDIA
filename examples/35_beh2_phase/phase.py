"""Lower excited sheet with either its physical sign links or matched positive links."""

import os

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import argparse
import csv
import time
from pathlib import Path

import numpy as np
from reference22 import initial

from generaldia.beh2_dynamics import EV
from generaldia.coupled_plane import CoupledPlane

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
CI = 1.8210298727888907


def make(stride, positive=False, metric=True):
    with np.load(HERE / "data" / f"scalar{stride}.npz") as f:
        u, v, e, su, sv = (f[k] for k in ("u", "v", "e", "su", "sv"))
    if not (np.isfinite(e).all() and np.diff(e, axis=-1).min() > 0):
        raise ValueError("Unresolved sheet")
    loop = np.sign(su[:, :-1] * sv[1:] * su[:, 1:] * sv[:-1])
    cells = np.argwhere(loop < 0)
    if len(cells) != 1 or min(abs(su).min(), abs(sv).min()) < 0.1:
        raise ValueError("Check sign links")
    i, j = cells[0]
    if not (u[i] < CI < u[i + 1] and v[j] < 0 < v[j + 1]):
        raise ValueError("Misplaced sign defect")
    if positive:
        su, sv = abs(su), abs(sv)
    su, sv = su[..., None, None], sv[..., None, None]
    box = CoupledPlane(u, v, e[..., 1, None, None], su, sv, metric=metric)
    return box, su, sv


def propagate(stride=1, positive=False, dt=0.0125, metric=True, suffix=""):
    t0 = time.monotonic()
    OUT.mkdir(exist_ok=True)
    label = ("positive" if positive else "berry") + str(stride) + suffix
    box, su, sv = make(stride, positive, metric)
    z = initial(box, su, sv, root=0)
    step = box.stepper(dt)
    period = 0.025
    if not np.isclose(round(period / dt) * dt, period):
        raise ValueError("Time grid mismatch")
    u, v = box.u[:, None], box.v[None, :]
    h = box.u[1] - box.u[0]
    det = (u > CI + 0.12) & (u < CI + 0.48)
    strip = det & (abs(v) < 0.06)
    edge = (np.minimum(u - u.min(), u.max() - u) < 0.08 - h / 2) | (
        np.minimum(v - v.min(), v.max() - v) < 0.08 - h / 2
    )
    frames = []
    rows = []
    for n in range(201):
        w = abs(z[..., 0]) ** 2
        rows.append(
            dict(
                time_fs=period * n,
                norm=w.sum(),
                energy_eV=box.energy(z) * EV,
                edge=w[edge].sum(),
                strip=w[strip].sum(),
                band=w[det[:, 0]].sum(),
                right=w[u[:, 0] > CI].sum(),
            )
        )
        if n % 40 == 0:
            print(label, n, rows[-1], round(time.monotonic() - t0, 1), flush=True)
            frames.append(w / h**2)
        if n < 200:
            for _ in range(round(period / dt)):
                z = step(z)
    with (OUT / f"{label}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if stride == 1 and not suffix:
        np.savez_compressed(OUT / f"{label}_3fs.npz", u=box.u, v=box.v, density=frames[3])
    np.savez_compressed(OUT / f"{label}.npz", u=box.u, v=box.v, density=frames, time=np.arange(6))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stride", type=int, choices=(1, 2), default=1)
    cli.add_argument("--positive", action="store_true")
    cli.add_argument("--half", action="store_true")
    args = cli.parse_args()
    propagate(
        args.stride,
        args.positive,
        0.00625 if args.half else 0.0125,
        suffix="_half" if args.half else "",
    )
