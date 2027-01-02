"""Rebuild physical overlap grids for up to 12 electronic states of planar BeH2."""

import os

if __name__ == "__main__":
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from electronic import basis, chars, mol_at, solve
from pyscf import gto

from generaldia.electronic_structure.determinant_overlaps import _exterior

CACHE = Path(__file__).resolve().parent / "scratch"
N = 12
U = 1.14 + np.arange(225) * 0.01
V = np.arange(65) * 0.02


def row_path(i):
    return CACHE / (f"row-{i // 2:03d}.npz" if i % 2 == 0 else f"mid-{i:03d}.npz")


def row(i):
    path = row_path(i)
    if path.exists():
        return
    idx = basis()[0]
    data = [solve(U[i], v, n=N + 1) for v in V]
    e, x, c, res = (np.asarray(x) for x in zip(*data, strict=True))
    states = x[:, :N].reshape(len(V), N, 1225)[..., idx]
    p = np.einsum("ijk,jk,ijk->i", x[0, :N], chars(1 << 2).reshape(35, 35), x[0, :N])
    if np.max(abs(abs(p) - 1)) > 1e-7:
        raise ValueError(f"Bad parity {i}, {p}")
    np.savez(path, e=e, x=states, c=c, res=res, p=np.sign(p))


@lru_cache(maxsize=3)
def read(i):
    with np.load(row_path(i)) as f:
        e, x, c, res, p = (f[k] for k in ("e", "x", "c", "res", "p"))
    r = np.zeros((len(V), N, 1225))
    r[..., basis()[0]] = x
    return e, r.reshape(len(V), N, 35, 35), c, res, p, [mol_at(U[i], v) for v in V]


def pair(x, j, y, k):
    _, a, b, _, _, m = x
    _, c, d, _, _, n = y
    S = gto.intor_cross("int1e_ovlp", m[j], n[k])
    D = _exterior(b[j].T @ S @ d[k], 3)
    return a[j].reshape(N, -1) @ (D @ c[k] @ D.T).reshape(N, -1).T


def edges(job):
    i, step = job
    x = read(i)
    e, _, _, res, p, _ = x
    sv = np.array([pair(x, j, x, j + 1) for j in range(len(V) - 1)])
    su = None
    if i + step < len(U):
        y = read(i + step)
        su = np.array([pair(x, j, y, j) for j in range(len(V))])
    return e, res, p, su, sv


def build(workers, refined):
    step = 1 if refined else 2
    indices = range(0, len(U), step)
    filename = "refined.npz" if refined else "grid.npz"
    CACHE.mkdir(parents=True, exist_ok=True)
    t = time.time()
    with ProcessPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(row, indices)):
            if i % 8 == 0:
                print(i, round(time.time() - t, 1), flush=True)
        rows = list(pool.map(edges, [(i, step) for i in indices], chunksize=4))
    e, res, p, su, sv = zip(*rows, strict=True)
    e = np.array(e)
    p = np.array(p)
    su, sv = np.stack(su[:-1]), np.array(sv)
    mirror = sv[:, ::-1].swapaxes(-1, -2).copy()
    mirror[:, -1] *= p[:, None, :]
    su = np.concatenate([su[:, :0:-1], su], axis=1)
    sv = np.concatenate([mirror, sv], axis=1)
    e = np.concatenate([e[:, :0:-1], e], axis=1)
    v = np.r_[-V[:0:-1], V]
    np.savez(CACHE / filename, u=U[::step], v=v, e=e, su=su, sv=sv, residual=np.max(res), p=p)
    print("Done", time.time() - t)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--refined", action="store_true", help="Also halve the longitudinal spacing")
    args = cli.parse_args()
    build(args.workers, False)
    if args.refined:
        build(args.workers, True)
