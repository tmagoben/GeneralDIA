"""Propagate the dev22 launch and record signed current densities, rates and occupancies."""

import os

if __name__ == "__main__":
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"

import csv
from pathlib import Path

import numpy as np
from reference22 import initial, load

from generaldia.nuclear_current import cut_flux, probability_current

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
CUT = 1.825


def run():
    OUT.mkdir(exist_ok=True)
    p, su, sv = load()
    z = initial(p, su, sv)
    advance = p.stepper(0.025)
    u, v = p.u, p.v
    du, dv = u[1] - u[0], v[1] - v[0]
    time = np.arange(201) * 0.025
    density = np.empty((len(time), 3, len(u), len(v)), dtype=np.float32)
    ju = np.empty((len(time), len(u), len(v)), dtype=np.float32)
    jv = np.empty_like(ju)
    flux = np.empty(len(time))
    i = np.searchsorted(u, CUT)
    rows = []
    for n, t in enumerate(time):
        q = abs(z) ** 2
        pop = q.sum(axis=(0, 1))
        a, b = probability_current(p, z)
        density[n] = np.moveaxis(q, 2, 0) / (du * dv)
        ju[n] = a
        jv[n] = b
        flux[n] = cut_flux(p, z, CUT)
        # Interpolate to the half-step detector via the six adjacent nodes.
        line = np.einsum("i,ij->j", np.array([3, -25, 150, 150, -25, 3]) / 256, a[i - 3 : i + 3])
        pos = line[v > 1e-8].sum() + line[len(v) // 2] / 2
        neg = line[v < -1e-8].sum() + line[len(v) // 2] / 2
        rows.append(
            dict(
                time_fs=t,
                p0=pop[0],
                p1=pop[1],
                p2=pop[2],
                p_right=q[i:].sum(),
                net_flux_fs=flux[n],
                positive_v_fs=pos * dv,
                negative_v_fs=neg * dv,
                central_right_lower=q[
                    (u[:, None] > CUT) & (abs(v)[None, :] <= 0.04000001), 1
                ].sum(),
                central_right_upper=q[
                    (u[:, None] > CUT) & (abs(v)[None, :] <= 0.04000001), 2
                ].sum(),
            )
        )
        if n % 25 == 0:
            print(n, t, flux[n], rows[-1]["p_right"], pop, flush=True)
        if n < len(time) - 1:
            z = advance(z)
    with (OUT / "flow.csv").open("w", encoding="utf-8", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    np.savez(OUT / "flow.npz", u=u, v=v, time=time, density=density, ju=ju, jv=jv, flux=flux)


if __name__ == "__main__":
    run()
