"""Local projected two-state potentials from independent FCI reference pairs."""

import os

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
from build_volume import chars, solve
from pyscf import gto
from scipy.stats import qmc

from generaldia.electronic_structure.determinant_overlaps import _exterior

HERE = Path(__file__).resolve().parent
U = np.linspace(1.38, 2.22, 15)
V = np.linspace(0.0, 0.48, 9)
A = V.copy()


@lru_cache
def chart(u):
    _, b, c, m, _ = solve(u, 0.0, 0.0, 5)
    pair = b[2:4].reshape(2, -1)
    parity = pair**2 @ chars(4)
    if np.min(abs(parity)) < 0.99999 or np.min(pair**2 @ chars(80)) < 0.99999:
        raise ValueError("Check electronic characters")
    return m, c, pair[np.argsort(parity)]


def node(xyz):
    e, b, c, m, err = solve(*xyz, 5)
    values = []
    for x0 in (1.8, 1.70, 1.94):
        mr, cr, r = chart(x0)
        s = gto.intor_cross("int1e_ovlp", mr, m)
        d = _exterior(cr.T @ s @ c, 3)
        overlap = r @ (d @ b[2:4] @ d.T).reshape(2, -1).T
        left, sigma, rt = np.linalg.svd(overlap)
        o = left @ rt
        h = (o * e[2:4]) @ o.T
        values.append([h[0, 0], h[1, 1], h[0, 1], min(sigma)])
    return values, min(e[4] - e[3], e[2] - e[1]), err


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--out", type=Path, default=HERE / "outputs" / "recomputed")
    args = cli.parse_args()
    pts = list(product(U, V, A))
    probes = qmc.scale(
        qmc.Sobol(3, scramble=True, seed=374).random_base2(6),
        [1.52, -0.22, -0.20],
        [2.04, 0.22, 0.28],
    )
    with ProcessPoolExecutor(args.workers) as pool:
        rows = []
        for i, r in enumerate(pool.map(node, pts, chunksize=3)):
            rows.append(r)
            if i % 150 == 0:
                print(i, flush=True)
        extra = list(pool.map(node, probes))
    f, g, err = zip(*rows, strict=True)
    fields = np.array(f).reshape(len(U), len(V), len(A), 3, 4)
    if abs(fields[:, 0, :, :, 2]).max() > 1e-9:
        raise ValueError("Reflection")
    fields[:, 0, :, :, 2] = 0.0
    args.out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        args.out / "pair.npz",
        u=U,
        v=V,
        a=A,
        fields=fields,
        outer_gap=np.min(g),
        residual=max(err),
        probes=probes,
        direct=[r[0] for r in extra],
    )
    print("minimum", np.min(fields[..., 3]), min(g), max(err))
