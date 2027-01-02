"""Rebuild independent scalar lower-sheet FCI grids staggered around the CI."""

import os

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from reference22 import reference

HERE = Path(__file__).resolve().parent
CI = 1.8210298727888907


def grid(step):
    h = 0.01 * step
    u = CI + (np.arange(224 // step) - 68 // step - 0.5) * h
    v = (np.arange(128 // step) + 0.5) * h
    return u, v


def sample(item):
    solve = reference("electronic").solve
    i, step, folder = item
    u, v = grid(step)
    path = folder / f"{i:03d}.npz"
    if path.exists():
        return
    values = [solve(u[i], y, n=3) for y in v]
    e, r, c, err = map(np.asarray, zip(*values, strict=True))
    np.savez(path, e=e, r=r[:, 1], c=c, res=err)


@lru_cache(maxsize=3)
def cache(i, step, folder):
    mol_at = reference("electronic").mol_at
    u, v = grid(step)
    with np.load(folder / f"{i:03d}.npz") as f:
        return f["e"], f["c"], f["r"], f["res"], [mol_at(u[i], y) for y in v]


def overlap(a, j, b, k):
    from pyscf import gto

    from generaldia.electronic_structure.determinant_overlaps import _exterior

    ao = gto.intor_cross("int1e_ovlp", a[4][j], b[4][k])
    d = _exterior(a[1][j].T @ ao @ b[1][k], 3)
    return (a[2][j] * (d @ b[2][k] @ d.T)).sum()


def links(item):
    mol_at = reference("electronic").mol_at
    i, step, folder = item
    u, v = grid(step)
    a = cache(i, step, folder)
    # Reflection in x changes the sign of Be px, including each occupied copy.
    c = np.diag([1, 1, -1, 1, 1, 1, 1]) @ a[1][0]
    reflected = (None, [c], a[2][:1], [0], [mol_at(u[i], -v[0])])
    middle = overlap(reflected, 0, a, 0)
    sv = [overlap(a, j, a, j + 1) for j in range(len(v) - 1)]
    su = None
    if i + 1 < len(u):
        b = cache(i + 1, step, folder)
        su = [overlap(a, j, b, j) for j in range(len(v))]
    return a[0], a[3].max(), su, np.r_[sv[::-1], middle, sv]


def build(step, workers, target):
    start = time.monotonic()
    u, v = grid(step)
    folder = HERE / "outputs" / f"scalar_cache{step}"
    folder.mkdir(exist_ok=True, parents=True)
    target.mkdir(exist_ok=True, parents=True)
    items = [(i, step, folder) for i in range(len(u))]
    with ProcessPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(sample, items)):
            if i % 16 == 0:
                print(step, i, len(items), round(time.monotonic() - start, 1), flush=True)
        rows = list(pool.map(links, items, chunksize=5))
    e, err, su, sv = zip(*rows, strict=True)
    e = np.asarray(e)
    su = np.asarray(su[:-1])
    sv = np.asarray(sv)
    su = np.concatenate((su[:, ::-1], su), axis=1)
    e = np.concatenate((e[:, ::-1], e), axis=1)
    v = np.r_[-v[::-1], v]
    flux = np.sign(su[:, :-1] * sv[1:] * su[:, 1:] * sv[:-1])
    ix = np.argwhere(flux < 0)
    print(
        "negative plaquettes",
        ix,
        "minimum",
        abs(su).min(),
        abs(sv).min(),
        "max residual",
        max(err),
        round(time.monotonic() - start, 1),
        flush=True,
    )
    np.savez_compressed(
        target / f"scalar{step}.npz", u=u, v=v, e=e, su=su, sv=sv, residual=max(err)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--out", type=Path, default=HERE / "outputs" / "recomputed")
    args = cli.parse_args()
    for d in (2, 1):
        build(d, args.workers, args.out)
