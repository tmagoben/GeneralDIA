"""Run dev21 in a sine basis. No electronic structure packages required."""

import os

if __name__ == "__main__":
    for var in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
        os.environ[var] = "1"
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline

from generaldia.beh2_dynamics import EV, SinePlane

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
DATA = HERE / "data"
PERIOD = 0.16
END = 80.0


def surface(degree=5):
    """Extend V(u,|v|) by exact reflection symmetry. V is relative to the previous minimum."""
    with np.load(DATA / "original.npz", allow_pickle=False) as old:
        ref = old["E0"].item()
    with np.load(DATA / "surface.npz", allow_pickle=False) as data:
        u = data["u"]
        v = data["v"]
        potential = data["energy"] - ref
        if max(data["residual"].max(), abs(data["spin"]).max()) > 1e-7 or data["gap"].min() <= 0:
            raise ValueError("Invalid electronic solutions")
    return RectBivariateSpline(
        u,
        np.r_[-v[:0:-1], v],
        np.c_[potential[:, :0:-1], potential],
        kx=degree,
        ky=degree,
        s=0,
    )


def plane(n=216, half=1.62, degree=5, separable=False):
    """n intervals per dimension. There are n-1 interior nodes."""
    if not 0 < half <= 1.62 or int(n) != n or n < 8:
        raise ValueError("Invalid domain or number of intervals")
    v = np.linspace(-half, half, n + 1)[1:-1]
    u = 2.00 + v
    fit = surface(degree)
    if separable:
        # Retain both one-dimensional cuts through the minimum.
        with np.load(DATA / "original.npz", allow_pickle=False) as original:
            eq = original["eq"].item()
        potential = fit(u, [0.0]) + fit([eq], v) - fit.ev(eq, 0.0)
    else:
        potential = fit(u, v)
    return SinePlane(u, v, 0.5 * (potential + potential[:, ::-1]))


def view_fraction(p, bounds, n=12):
    """Fraction of each quadrature cell inside an R, b rectangle, by subcell sampling."""
    lo, hi, angle = bounds
    width = p.u[1] - p.u[0]
    samples = ((np.arange(n) + 0.5) / n - 0.5) * width
    mask = np.zeros(p.V.shape)
    slope = np.tan(np.deg2rad(angle) / 2)
    for i in samples:
        x = p.u[:, None] + i
        for j in samples:
            y = p.v[None, :] + j
            rr = x * x + y * y
            mask += (rr >= lo**2) & (rr <= hi**2) & (abs(y) <= x * slope)
    return mask / n**2


def observe(p):
    """All moments are over the full box. No state is normalized during propagation."""
    bend = np.rad2deg(p.b)
    first = p.gaussian()
    old = view_fraction(p, (1.21, 1.45, 24))
    crop = view_fraction(p, (1.02, 1.74, 40))
    d = p.u[1] - p.u[0]
    wall = p.v[-1] + d
    edge = (abs(p.u[:, None] - 2.00) > wall - 0.12 + 1e-10) | (
        abs(p.v[None, :]) > wall - 0.12 + 1e-10
    )

    def record(psi, t):
        prob = abs(psi) ** 2
        norm = prob.sum()
        mean_r = (p.R * prob).sum() / norm
        mean_b = (bend * prob).sum() / norm
        peak = prob * p.R / 2 * np.pi / 180 / p.area
        arg = np.unravel_index(peak.argmax(), peak.shape)
        return dict(
            time_fs=t,
            norm=norm,
            energy_eV=p.energy(psi) * EV,
            R_A=mean_r,
            b_deg=mean_b,
            sigma_R_A=np.sqrt((prob * (p.R - mean_r) ** 2).sum() / norm),
            sigma_b_deg=np.sqrt((prob * (bend - mean_b) ** 2).sum() / norm),
            peak_per_A_deg=peak[arg],
            peak_R_A=p.R[arg],
            peak_b_deg=bend[arg],
            parity=np.vdot(psi, psi[:, ::-1]).real,
            return_probability=abs(np.vdot(first, psi)) ** 2,
            old_window_mass=np.sum(prob * old),
            crop_mass=np.sum(prob * crop),
            edge_mass=prob[edge].sum(),
        )

    return record


def run(
    n=216,
    half=1.62,
    degree=5,
    dt=0.04,
    end=END,
    folder=OUT,
    name="main",
    save=True,
    separable=False,
):
    p = plane(n, half, degree, separable)
    step = p.stepper(dt)
    stride = round(PERIOD / dt)
    frames = round(end / PERIOD) + 1
    if dt <= 0 or abs(dt * stride - PERIOD) > 1e-10 or abs(end - (frames - 1) * PERIOD) > 1e-10:
        raise ValueError("Time step must divide sample period, and period must divide duration")
    folder.mkdir(parents=True, exist_ok=True)
    psi = p.gaussian()
    measure = observe(p)
    if save:
        history = np.lib.format.open_memmap(
            folder / f"{name}_psi.npy",
            mode="w+",
            dtype="complex128",
            shape=(frames, *p.V.shape),
        )
    with (folder / f"{name}.csv").open("w", newline="", encoding="utf-8") as log:
        for i in range(frames):
            record = measure(psi, PERIOD * i)
            if i == 0:
                writer = csv.DictWriter(log, fieldnames=list(record))
                writer.writeheader()
            writer.writerow(record)
            if save:
                history[i] = psi
            if i % 100 == 0:
                print(
                    name,
                    round(record["time_fs"], 4),
                    "fs   norm",
                    round(record["norm"], 12),
                    " E",
                    round(record["energy_eV"], 10),
                    flush=True,
                )
            if i < frames - 1:
                for _ in range(stride):
                    psi = step(psi)
    if save:
        history.flush()
    np.savez_compressed(
        folder / f"{name}_final.npz",
        psi=psi,
        u=p.u,
        v=p.v,
        n=n,
        half=half,
        degree=degree,
        dt=dt,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    run(folder=args.out)
