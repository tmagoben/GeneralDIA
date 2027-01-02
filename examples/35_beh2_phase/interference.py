"""Prepare two mirror-related packets with a controlled relative phase."""

import os

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
import argparse
import csv
from pathlib import Path

import numpy as np
from reference22 import BASE, initial, load

from generaldia.beh2_dynamics import EV

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
CI = 1.8210298727888907


def run(stride=1, dt=0.025):
    OUT.mkdir(parents=True, exist_ok=True)
    p, su, sv = load(stride=stride)
    u = p.u[:, None]
    v = p.v[None, :]
    with np.load(BASE / f"data/grid{stride}.npz") as f:
        parity = f["parity"][1:-1]
    mid = len(p.v) // 2

    def reflect(state):
        # Negative-v states in dev22 are the x reflections of positive-v
        # states. At v=0 we must also act on the electronic x parities.
        image = state[:, ::-1].copy()
        image[:, mid] *= parity
        # The incoming lower excitation has odd electronic x parity.
        return -image

    x = initial(p, su, sv, offset=0.14)
    y = initial(p, su, sv, offset=-0.14)
    np.testing.assert_allclose(reflect(x), y, atol=1e-12, rtol=0)
    overlap = np.vdot(x, y).real
    together = np.sqrt(2 * (1 + overlap))
    opposite = np.sqrt(2 * (1 - overlap))
    print(
        "overlap",
        overlap,
        "energies eV",
        *[p.energy(q) * EV for q in (x, y, (x + y) / together, (x - y) / opposite)],
        flush=True,
    )
    step = p.stepper(dt)
    signal = []
    window = (u > CI) & (abs(v) <= 0.0400001)
    h = p.u[1] - p.u[0]
    wall = (np.minimum(u - u.min(), u.max() - u) < 0.08 - h / 2) | (
        np.minimum(v - v.min(), v.max() - v) < 0.08 - h / 2
    )
    shapes = []
    for index in range(201):
        even = (x + y) / together
        odd = (x - y) / opposite
        weights = [(abs(x) ** 2 + abs(y) ** 2) * 0.5, abs(even) ** 2, abs(odd) ** 2]
        vals = dict(
            time_fs=index * 0.025,
            initial_overlap=overlap,
            overlap_error=abs(np.vdot(x, y) - overlap),
            mirror_error=np.linalg.norm(reflect(x) - y),
        )
        for slug, w in zip(("mixture", "inphase", "antiphase"), weights, strict=True):
            vals[slug + "_p2"] = w[..., 2].sum()
            vals[slug + "_norm"] = w.sum()
            vals[slug + "_lower_center"] = w[window, 1].sum()
            vals[slug + "_upper_center"] = w[window, 2].sum()
            vals[slug + "_edge"] = w[wall].sum()
            vals[slug + "_lower_axis_Ainv"] = w[u[:, 0] > CI, mid, 1].sum() / h
            vals[slug + "_upper_axis_Ainv"] = w[u[:, 0] > CI, mid, 2].sum() / h
        if index in (0, 40, 80, 120, 160, 200):
            print(
                index,
                *(round(vals[k + "_p2"], 7) for k in ("mixture", "inphase", "antiphase")),
                vals["mirror_error"],
                flush=True,
            )
            shapes.append(np.stack([w[..., 1:].sum(axis=0).T / h for w in weights]))
        signal.append(vals)
        if index < 200:
            for _ in range(round(0.025 / dt)):
                x, y = step(x), step(y)
    with (OUT / f"interference{stride}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(signal[0]))
        writer.writeheader()
        writer.writerows(signal)
    np.savez_compressed(
        OUT / f"interference{stride}.npz", v=p.v, profiles=shapes, time=np.arange(6)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stride", type=int, choices=(1, 2), default=1)
    run(cli.parse_args().stride)
