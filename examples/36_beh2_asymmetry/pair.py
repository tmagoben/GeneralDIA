"""Exploratory two-channel 3D propagation in a fixed-reference polar frame."""

import os

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.fft import dstn
from scipy.interpolate import make_interp_spline

from generaldia.beh2_dynamics import AUTIME, BOHR, EV, _frequencies, masses

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
PERIOD = 0.0125


def fit(u, v, a, chart=0, k=5):
    with np.load(HERE / "data" / "pair.npz") as f:
        x, y, z, raw = (f[name] for name in ("u", "v", "a", "fields"))
    field = np.pad(
        raw[:, :, :, chart], ((0, 0), (len(y) - 1, 0), (len(z) - 1, 0), (0, 0)), mode="reflect"
    )
    field[:, : len(y) - 1, :, 2] *= -1
    for i, (axis, pts) in enumerate(
        zip((x, np.r_[-y[:0:-1], y], np.r_[-z[:0:-1], z]), (u, v, a), strict=True)
    ):
        if np.min(pts) < axis[0] or np.max(pts) > axis[-1]:
            raise ValueError("Extrapolation")
        field = make_interp_spline(axis, field, k=k, axis=i)(pts)
    return np.moveaxis(field, -1, 0)


def kinetic(z):
    return dstn(z, type=1, norm="ortho", axes=(1, 2, 3), workers=1)


def run(case):
    OUT.mkdir(exist_ok=True)
    sizes = (56, 64, 64) if case in ("fine", "matched_fine") else (42, 48, 48)
    u, v, a = [
        np.linspace(lo, hi, n + 1)[1:-1]
        for (lo, hi), n in zip(((1.38, 2.22), (-0.48, 0.48), (-0.48, 0.48)), sizes, strict=True)
    ]
    chart = {"left": 1, "right": 2}.get(case, 0)
    h, j, w, sigma = fit(u, v, a, chart, 3 if case == "cubic" else 5)
    mu, mv = masses()
    t = (
        _frequencies(u, mu)[:, None, None]
        + _frequencies(v, mv)[None, :, None]
        + _frequencies(a, mv)[None, None, :]
    )
    half = 0.5 * (j - h)
    center = 0.5 * (j + h)
    gap = np.hypot(half, w)
    if gap.min() < 1e-10:
        raise ValueError("Unresolved adiabatic node")
    theta = 0.5 * np.arctan2(w, half)
    co, si = np.cos(theta), np.sin(theta)
    x, y, z = u[:, None, None], v[None, :, None], a[None, None, :]
    offset = 0 if case in ("centered", "matched", "matched_fine") else 0.08
    psi = np.exp(
        -0.25
        * (((x - 1.675) / 0.043) ** 2 + ((y - 0.02) / 0.048) ** 2 + ((z - offset) / 0.045) ** 2)
        + 24j * (x - 1.675) / BOHR
    )
    psi = psi / np.linalg.norm(psi)
    momentum = 24.0
    if case in ("matched", "matched_fine"):
        from scipy.optimize import brentq

        def mismatch(p):
            trial = psi * np.exp(1j * (p - 24) * (x - 1.675) / BOHR)
            return (
                np.sum(abs(trial) ** 2 * h) + np.sum(abs(kinetic(trial[None])[0]) ** 2 * t)
            ) * EV - 13.149090471286021

        momentum = brentq(mismatch, 22.0, 26.0, xtol=1e-12)
        psi *= np.exp(1j * (momentum - 24) * (x - 1.675) / BOHR)
    state = np.array([psi, np.zeros_like(psi)])
    edge = (
        (np.minimum(x - 1.38, 2.22 - x) < 0.0600001) | (abs(y) > 0.4199999) | (abs(z) > 0.4199999)
    )

    def operators(interval):
        c = np.exp(-1j * center * interval)
        fac = 1j * c * np.sin(interval * gap) / gap
        a0 = c * np.cos(interval * gap)
        return a0 + fac * half, -fac * w, a0 - fac * half

    def mv(m, b):
        return np.array([m[0] * b[0] + m[1] * b[1], m[1] * b[0] + m[2] * b[1]])

    k = 1 / (2 - 2 ** (1 / 3))
    nsub = 2 if case == "half" else 1
    dt = PERIOD / nsub / AUTIME
    outside = operators(0.5 * k * dt)
    inside = operators(0.5 * (1 - k) * dt)
    kin1 = np.exp(-1j * t * (k * dt))
    kin2 = np.exp(-1j * t * ((1 - 2 * k) * dt))

    def step(b):
        b = mv(outside, b)
        for kin, pot in ((kin1, inside), (kin2, inside), (kin1, outside)):
            b = mv(pot, kinetic(kin * kinetic(b)))
        return b

    rows = []
    history = np.empty((101, *state.shape), np.float32) if case == "main" else None
    for i in range(101):
        weights = np.array(
            [abs(co * state[0] - si * state[1]) ** 2, abs(si * state[0] + co * state[1]) ** 2]
        )
        mass = weights.sum(axis=0)
        if history is not None:
            history[i] = weights
        energy = np.sum(mass * center + (weights[1] - weights[0]) * gap) + np.sum(
            abs(kinetic(state)) ** 2 * t
        )
        rows.append(
            dict(
                time_fs=i * PERIOD,
                momentum_au=momentum,
                p_lower=weights[0].sum(),
                p_upper=weights[1].sum(),
                norm=mass.sum(),
                energy_eV=energy * EV,
                edge=mass[edge].sum(),
                weak=mass[sigma < 0.85].sum(),
                very_weak=mass[sigma < 0.70].sum(),
                u_A=np.sum(mass * x),
                v_A=np.sum(mass * y),
                a_A=np.sum(mass * z),
            )
        )
        if i % 25 == 0:
            print(case, i, rows[-1], flush=True)
        if i < 100:
            for _ in range(nsub):
                state = step(state)
    np.savez(OUT / f"endpoint_{case}.npz", state=state)
    if history is not None:
        np.savez(
            OUT / "pair_movie.npz", u=u, v=v, a=a, weights=history, time=np.arange(101) * PERIOD
        )
    with (OUT / f"pair_{case}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--case",
        choices=[
            "main",
            "left",
            "right",
            "centered",
            "matched",
            "matched_fine",
            "half",
            "fine",
            "cubic",
        ],
        default="main",
    )
    run(cli.parse_args().case)
