"""Excited-state wave packet at the BeH2 A1 intersection."""

import os

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from generaldia.beh2_dynamics import BOHR, EV
from generaldia.coupled_plane import CoupledPlane

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
PERIOD = 0.025


def load(stride=1, shrink=False, metric=True, control=False, pair_only=False):
    with np.load(HERE / "data" / f"grid{stride}.npz", allow_pickle=False) as data:
        u, v, e, su, sv = (data[k] for k in ("u", "v", "e", "su", "sv"))
    if shrink:
        a = round(0.16 / (u[1] - u[0]))
        b = round(0.06 / (u[1] - u[0]))
        u, v, e, su, sv = u[b:-a], v[a:-a], e[b:-a, a:-a], su[b:-a, a:-a], sv[b:-a, a:-a]
    V = e[..., :3, None] * np.eye(3)
    if pair_only:
        # Reproject to the excited pair, padding with an unoccupied spectator.
        for block in (su, sv):
            block[..., 0, :] = 0.0
            block[..., :, 0] = 0.0
            block[..., 0, 0] = 1.0
    if control:
        su = np.broadcast_to(np.eye(3), su.shape)
        sv = np.broadcast_to(np.eye(3), sv.shape)
    return CoupledPlane(u, v, V, su, sv, metric=metric), su, sv


def smooth_phase(su, sv, root, iu, iv):
    # The sign choice along the middle column, then across each row,
    # fixes the initial eigenvector on its contractible support.
    s = su[..., root, root]
    t = sv[..., root, root]
    p = np.ones((len(s) + 1, s.shape[1]))
    p[iu, iv + 1 :] = np.cumprod(np.sign(t[iu, iv:]))
    p[iu, :iv] = np.cumprod(np.sign(t[iu, :iv][::-1]))[::-1]
    p[iu + 1 :] = p[iu] * np.cumprod(np.sign(s[iu:]), axis=0)
    p[:iu] = p[iu] * np.cumprod(np.sign(s[:iu][::-1]), axis=0)[::-1]
    return p[1:-1, 1:-1]


def initial(box, su, sv, root=1, offset=0.02, momentum=18.0, width=0.055):
    u, v = box.u[:, None], box.v[None, :]
    a = 1.60
    phase = smooth_phase(
        su, sv, root, 1 + int(np.argmin(abs(box.u - a))), 1 + int(np.argmin(abs(box.v)))
    )
    z = np.zeros(box.shape, complex)
    # Smooth cutoff just before the intersection avoids a sign cut in the tail.
    taper = np.where(u >= 1.82, 0.0, np.cos(np.pi / 2 * np.clip((u - 1.76) / 0.06, 0, 1)) ** 2)
    z[..., root] = (
        phase
        * taper
        * np.exp(
            -0.25 * ((u - a) / 0.04) ** 2
            - 0.25 * ((v - offset) / width) ** 2
            + 1j * momentum * (u - a) / BOHR
        )
    )
    return z / np.linalg.norm(z)


def stats(p, z, t):
    u, v = p.u[:, None], p.v[None, :]
    r, b = np.hypot(u, v), np.rad2deg(2 * np.arctan2(v, u))
    du = p.u[1] - p.u[0]
    edge = (np.minimum(u - p.u[0], p.u[-1] - u) < 0.08 - du / 2) | (
        np.minimum(v - p.v[0], p.v[-1] - v) < 0.08 - du / 2
    )
    q = abs(z) ** 2
    totals = q.sum(axis=(0, 1))
    out = dict(
        time_fs=t,
        norm=totals.sum(),
        energy_eV=p.energy(z) * EV,
        edge_mass=q[edge].sum(),
        p0=totals[0],
        p1=totals[1],
        p2=totals[2],
    )
    for k in (1, 2):
        if totals[k] < 1e-12:
            for prop, unit in [("R", "A"), ("b", "deg"), ("sd_R", "A"), ("sd_b", "deg")]:
                out[f"{prop}{k}_{unit}"] = None
            continue
        weights = q[:, :, k] / totals[k]
        out[f"R{k}_A"] = (weights * r).sum()
        out[f"b{k}_deg"] = (weights * b).sum()
        out[f"sd_R{k}_A"] = np.sqrt((weights * (r - out[f"R{k}_A"]) ** 2).sum())
        out[f"sd_b{k}_deg"] = np.sqrt((weights * (b - out[f"b{k}_deg"]) ** 2).sum())
    out["p_beyond_ci"] = q[u[:, 0] > 1.82102987279].sum()
    out["p1_wings"] = q[..., 1][abs(b) > 10].sum()
    out["p2_wings"] = q[..., 2][abs(b) > 10].sum()
    out["branch_overlap"] = (
        np.sum(abs(z[..., 1]) * abs(z[..., 2])) / np.sqrt(totals[1] * totals[2])
        if min(totals[1:]) >= 1e-12
        else None
    )
    return out


def run(
    key="main",
    stride=1,
    dt=0.025,
    end=5.0,
    order=4,
    root=1,
    offset=0.02,
    momentum=18.0,
    width=0.055,
    shrink=False,
    metric=True,
    control=False,
    pair_only=False,
    save=False,
):
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    p, su, sv = load(stride, shrink, metric, control, pair_only)
    z = initial(p, su, sv, root, offset, momentum, width)
    step = p.stepper(dt, order)
    samples = round(end / PERIOD)
    every = round(PERIOD / dt)
    if not np.isclose(samples * PERIOD, end) or not np.isclose(every * dt, PERIOD):
        raise ValueError("incompatible times")
    record = []
    density = []
    with (OUT / (key + ".csv")).open("w", newline="", encoding="utf-8") as f:
        for i in range(samples + 1):
            row = stats(p, z, PERIOD * i)
            record.append(row)
            if not i:
                w = csv.DictWriter(f, fieldnames=list(row))
                w.writeheader()
            w.writerow(row)
            if save:
                density.append(np.moveaxis(abs(z) ** 2, 2, 0))
            if i % 40 == 0:
                print(
                    key,
                    i * PERIOD,
                    *(
                        f"{row[k]:.7g}" if row[k] is not None else "-"
                        for k in [
                            "p0",
                            "p1",
                            "p2",
                            "R1_A",
                            "R2_A",
                            "branch_overlap",
                            "edge_mass",
                            "energy_eV",
                        ]
                    ),
                    round(time.time() - t0, 1),
                    flush=True,
                )
                f.flush()
            if i < samples:
                for _ in range(every):
                    z = step(z)
    if save:
        np.savez(
            OUT / (key + ".npz"),
            density=density,
            time=PERIOD * np.arange(samples + 1),
            u=p.u,
            v=p.v,
        )
    np.save(OUT / (key + "_final.npy"), z)
    return record


CASES = {
    "main": {"save": True},
    "half_dt": {"dt": 0.0125},
    "coarse": {"stride": 2},
    "smaller": {"shrink": True},
    "offset": {"offset": 0.14},
    # Momentum found by matching the initial full-grid energy to the main run.
    "matched_offset": {"offset": 0.14, "momentum": 18.644820644282767},
    "ground": {"root": 0, "end": 3.0},
    "uncoupled": {"control": True, "dt": 0.0125},
    "pair_only": {"pair_only": True},
    "no_metric": {"metric": False},
}

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--case", choices=[*CASES, "all"], default="main")
    args = cli.parse_args()
    for label, options in CASES.items():
        if args.case in ("all", label):
            run(key=label, **options)
