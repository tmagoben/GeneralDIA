"""Follow the excited-state intersection along the asymmetric coordinate."""

import os

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from build_volume import HERE, chars, solve
from pyscf import gto
from scipy.optimize import brentq

from generaldia.beh2_dynamics import EV
from generaldia.electronic_structure.determinant_overlaps import _exterior


def signed_gap(u, a):
    e, b, *_ = solve(u, 0.0, a, 5)
    pair = b[2:4].reshape(2, -1)
    reflection = (pair * chars(4)) @ pair.T
    # This trace is stable even at a degeneracy where raw roots may rotate.
    np.testing.assert_allclose(np.linalg.eigvalsh(reflection), [-1.0, 1.0], atol=1.0e-7, rtol=0)
    return np.dot(np.diag(reflection), e[2:4] - np.mean(e[2:4])) * EV


def loop(center, a, n):
    angles = (np.arange(n) + 0.25) * (2 * np.pi / n)
    samples = [solve(center + 0.02 * np.cos(x), 0.02 * np.sin(x), a, 5) for x in angles]
    overlap = []
    for (_, p, c, m, _), (_, q, d, later, _) in zip(
        samples, samples[1:] + samples[:1], strict=True
    ):
        s = gto.intor_cross("int1e_ovlp", m, later)
        det = _exterior(c.T @ s @ d, 3)
        overlap.append(np.sum(p[2:4] * (det @ q[2:4] @ det.T), axis=(1, 2)))
    return np.sign(np.prod(overlap, axis=0)), np.min(abs(np.array(overlap)))


def trace(a):
    u = brentq(signed_gap, 1.71, 1.85, args=(a,), xtol=1e-11)
    e = solve(u, 0.0, a, 5)[0] * EV
    gap_at_origin = abs(signed_gap(1.8210298727888907, a))
    h = 0.0005
    du = abs(signed_gap(u + h, a) - signed_gap(u - h, a)) / (2 * h)
    dv = np.diff(solve(u, h, a, 5)[0][2:4])[0] * EV / h
    minor = min(e[4] - e[3], e[2] - e[1])
    # The space includes states odd under z reflection at a=0.
    data = dict(
        a_A=a,
        u_A=u,
        energy_eV=e[2],
        gap_eV=e[3] - e[2],
        outer_gap_eV=minor,
        original_u_gap_eV=gap_at_origin,
        du_eV_A=du,
        dv_eV_A=dv,
    )
    for n in (12, 24):
        for key, center, target in [("encircling", u, -1), ("shifted", u + 0.06, 1)]:
            signs, minimum = loop(center, a, n)
            if not np.all(signs == target) or minimum < 0.5:
                raise ValueError("Ambiguous loop sign")
            data[f"{key}{n}_min"] = minimum
            for i, s in enumerate(signs):
                data[f"{key}{n}_rank{i + 2}"] = int(s)
    print(a, u, e[2], gap_at_origin, du, dv, flush=True)
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    out = HERE / "outputs"
    out.mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(trace, [0.0, 0.04, 0.08, 0.12, 0.16, 0.20, 0.24, -0.12]))
    with (out / "seam.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
