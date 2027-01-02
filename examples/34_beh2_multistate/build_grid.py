"""Calculate three even-even singlets, a fourth-root gap and physical overlaps."""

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
from electronic import chars, mol_at, solve
from pyscf import gto

from generaldia.beh2_dynamics import EV
from generaldia.electronic_structure.determinant_overlaps import _exterior

HERE = Path(__file__).resolve().parent
U = 1.14 + np.arange(225) * 0.01
V = np.arange(129) * 0.01
MASK = chars(1 << 2).reshape(35, 35)
FOLDER = HERE / "outputs" / "electronic_cache"


def row(task):
    i, parity = task
    folder = FOLDER / str(parity)
    path = folder / f"{i:03d}.npz"
    if path.exists():
        return
    vs = V[parity::2]
    data = [solve(U[i], v, n=4) for v in vs]
    e, r, c, res = map(np.asarray, zip(*data, strict=True))
    np.savez(path, e=e, r=r[:, :3], c=c, res=res)


def fetch(i, stride):
    if stride == 2:
        with np.load(FOLDER / "0" / f"{i:03d}.npz") as f:
            return {k: f[k] for k in f.files}
    data = {}
    for par in (0, 1):
        with np.load(FOLDER / str(par) / f"{i:03d}.npz") as f:
            for k in f.files:
                if not par:
                    data[k] = np.empty((len(V), *f[k].shape[1:]))
                data[k][par::2] = f[k]
    return data


@lru_cache(maxsize=3)
def fixed(i, stride):
    d = fetch(i, stride)
    # Choose definite reflection in x at v=0. A mixed eigenpair at a grid
    # point would require explicit resolution before this symmetry reduction.
    sign = np.einsum("kij,ij,kij->k", d["r"][0], MASK, d["r"][0])
    if np.max(abs(abs(sign) - 1)) > 1e-8:
        raise ValueError("Resolve x reflection first")
    return d, np.sign(sign), [mol_at(U[i], v) for v in V[::stride]]


def pair(left, j, r, k):
    a, _, m = left
    b, _, n = r
    ao = gto.intor_cross("int1e_ovlp", m[j], n[k])
    det_overlap = _exterior(a["c"][j].T @ ao @ b["c"][k], 3)
    return a["r"][j].reshape(3, -1) @ (det_overlap @ b["r"][k] @ det_overlap.T).reshape(3, -1).T


def links(task):
    i, stride = task
    N = len(V[::stride])
    left = fixed(i, stride)
    d, s, _ = left
    v = np.array([pair(left, j, left, j + 1) for j in range(N - 1)])
    u = None
    if i + stride < len(U):
        other = fixed(i + stride, stride)
        u = np.array([pair(left, j, other, j) for j in range(N)])
    return d["e"], d["res"], s, u, v


def assemble(stride, workers):
    t = time.time()
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(links, [(i, stride) for i in range(0, len(U), stride)], chunksize=4))
    e, res, s, su, sv = zip(*rows, strict=True)
    e = np.array(e)
    s = np.array(s)
    su = np.stack(su[:-1])
    sv = np.array(sv)
    # At negative v use x-reflected positive-v eigenvectors, with x parities on the seam.
    lu = su[:, 1:][:, ::-1].copy()
    lv = sv[:, ::-1].swapaxes(-1, -2).copy()
    lv[:, -1] *= s[:, None, :]
    e = np.concatenate((e[:, 1:][:, ::-1], e), axis=1)
    su = np.concatenate((lu, su), axis=1)
    sv = np.concatenate((lv, sv), axis=1)
    v = V[::stride]
    v = np.concatenate((-v[:0:-1], v))
    u = U[::stride]
    print(
        "full",
        stride,
        "u,v",
        len(u),
        len(v),
        "smin",
        np.linalg.svd(su, compute_uv=False).min(),
        np.linalg.svd(sv, compute_uv=False).min(),
        "gap eV",
        ((e[:, :, 3] - e[:, :, 2]) * EV).min(),
        "residual max",
        np.max(res),
        "link seconds",
        time.time() - t,
        flush=True,
    )
    (HERE / "outputs" / "recomputed").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "outputs" / "recomputed" / f"grid{stride}.npz",
        u=u,
        v=v,
        e=e,
        su=su,
        sv=sv,
        parity=s,
        residual_max=np.max(res),
    )


def run(workers, fine):
    for parity in (0, 1):
        (FOLDER / str(parity)).mkdir(exist_ok=True, parents=True)
    for step in [2, 1] if fine else [2]:
        tasks = [
            (i, p)
            for i in range(0, len(U), step)
            for p in ([0, 1] if step == 1 else [0])
            if not (FOLDER / str(p) / f"{i:03d}.npz").exists()
        ]
        t = time.time()
        if tasks:
            with ProcessPoolExecutor(workers) as pool:
                for k, _ in enumerate(pool.map(row, tasks)):
                    if k % 15 == 0 or k + 1 == len(tasks):
                        print("FCI", k + 1, len(tasks), time.time() - t, flush=True)
        assemble(step, workers)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--fine", action="store_true")
    args = cli.parse_args()
    run(args.workers, args.fine)
