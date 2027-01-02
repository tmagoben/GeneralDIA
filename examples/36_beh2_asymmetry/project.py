"""Reintegrate the upper adiabatic projector using the same final sine coefficients."""

import os

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
import argparse
import csv
from pathlib import Path

import numpy as np
from pair import fit
from scipy.fft import dstn

HERE = Path(__file__).resolve().parent
NAMES = ("main", "matched", "fine", "matched_fine")


def sine(x, axes, shape=None):
    return dstn(x, s=shape, axes=axes, type=1, norm="ortho", workers=1)


def measure(coefficients, nu, nv, na):
    u, v, a = [
        np.linspace(lo, hi, n + 1)[1:-1]
        for (lo, hi), n in zip(
            [(1.38, 2.22), (-0.48, 0.48), (-0.48, 0.48)], (nu, nv, na), strict=True
        )
    ]
    z = {}
    for k, c in coefficients.items():
        if min(nu - c.shape[1], nv - c.shape[2], na - c.shape[3]) < 1:
            continue
        z[k] = sine(c, [-1], (na - 1,))
    norm = dict.fromkeys(z, 0.0)
    upper = dict.fromkeys(z, 0.0)
    for start in range(0, len(a), 6):
        cut = slice(start, start + 6)
        h, j, w, _ = fit(u, v, a[cut])
        theta = 0.5 * np.arctan2(w, 0.5 * (j - h))
        co, si = np.cos(theta), np.sin(theta)
        for k, t in z.items():
            x, y = sine(t[..., cut], [1, 2], (nu - 1, nv - 1))
            norm[k] += np.sum(abs(x) ** 2 + abs(y) ** 2)
            upper[k] += np.sum(abs(si * x + co * y) ** 2)
    np.testing.assert_allclose(list(norm.values()), 1.0, atol=1e-10, rtol=0)
    return [dict(case=k, nu=nu, nv=nv, na=na, norm=norm[k], p_upper=upper[k]) for k in z]


def run(folder):
    coeff = {}
    for name in NAMES:
        with np.load(folder / f"endpoint_{name}.npz") as f:
            coeff[name] = sine(f["state"], [1, 2, 3])
    with (folder / "project.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["case", "nu", "nv", "na", "norm", "p_upper"], lineterminator="\n"
        )
        writer.writeheader()
        for grid in [
            (42, 48, 48),
            (56, 64, 64),
            (84, 96, 64),
            (112, 128, 64),
            (168, 192, 64),
            (224, 256, 64),
            (336, 384, 64),
            (336, 384, 96),
        ]:
            rows = measure(coeff, *grid)
            writer.writerows(rows)
            stream.flush()
            print(grid, [round(r["p_upper"], 8) for r in rows], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=HERE / "outputs")
    run(cli.parse_args().folder)
