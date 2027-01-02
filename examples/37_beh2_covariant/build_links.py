"""Compute nonnegative v, a sector of the BeH2 Hamiltonian and physical links with PySCF."""

import os

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from pyscf import gto

from generaldia.electronic_structure.determinant_overlaps import _exterior

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "36_beh2_asymmetry"))
from build_volume import basis, chars, mol_at, solve  # noqa: E402


def nodes(m):
    return (
        np.linspace(1.38, 2.22, 14 * m + 1),
        np.linspace(0.0, 0.48, 8 * m + 1),
        np.linspace(0.0, 0.48, 8 * m + 1),
    )


@lru_cache
def reference():
    _, b, c, m, _ = solve(1.8, 0.0, 0.0, 5)
    r = b[:4].reshape(4, -1)
    if not np.allclose(r**2 @ chars(4), [1, -1, -1, 1], atol=1e-8):
        raise ValueError("Reference convention")
    return m, c, r


def polar_node(u, v, a):
    mr, cr, r = reference()
    e, b, c, m, err = solve(u, v, a, 5)
    d = _exterior(cr.T @ gto.intor_cross("int1e_ovlp", mr, m) @ c, 3)
    s = r @ (d @ b[:4] @ d.T).reshape(4, -1).T
    left, sig, rt = np.linalg.svd(s[2:, 2:])
    o = np.eye(4)
    o[:2, :2] = np.diag(np.where(np.diag(s[:2, :2]) < 0, -1.0, 1.0))
    o[2:, 2:] = left @ rt
    x = o @ b[:4].reshape(4, -1)
    xp = x**2 @ chars(4) if v == 0 else np.zeros(4)
    zp = x**2 @ chars(80) if a == 0 else np.zeros(4)
    return (o * e[:4]) @ o.T, x[:, basis()[0]], c, err, sig[-1], xp, zp, e[4] - e[3]


def row(item):
    i, m, path = item
    u, v, a = nodes(m)
    target = path / f"{i}.npz"
    if target.exists():
        return i
    rec = [polar_node(u[i], y, z) for y in v for z in a]
    data = {}
    for k, values in zip(
        ("h", "b", "c", "res", "sigma", "xp", "zp", "gap"), zip(*rec, strict=True), strict=True
    ):
        values = np.asarray(values)
        data[k] = values.reshape(len(v), len(a), *values.shape[1:])
    with target.with_suffix(".tmp").open("wb") as f:
        np.savez(f, **data)
    target.with_suffix(".tmp").replace(target)
    return i


@lru_cache(maxsize=2)
def load(i, m, path):
    with np.load(path / f"{i}.npz") as z:
        data = {k: z[k] for k in z.files}
    u, v, a = nodes(m)
    b = np.zeros((len(v), len(a), 4, 1225))
    b[:, :, :, basis()[0]] = data.pop("b")
    data["b"] = b.reshape(len(v), len(a), 4, 35, 35)
    data["mol"] = [[mol_at(u[i], y, z) for z in a] for y in v]
    return data


def overlap(x, j, k, y, l1, l2):
    s = gto.intor_cross("int1e_ovlp", x["mol"][j][k], y["mol"][l1][l2])
    d = _exterior(x["c"][j, k].T @ s @ y["c"][l1, l2], 3)
    return x["b"][j, k].reshape(4, -1) @ (d @ y["b"][l1, l2] @ d.T).reshape(4, -1).T


def links(item):
    i, m, path = item
    u, v, a = nodes(m)
    x = load(i, m, path)
    y = load(i + 1, m, path) if i + 1 < len(u) else None
    su = np.empty_like(x["h"]) if y else None
    sv = np.empty_like(x["h"][:-1])
    sa = np.empty_like(x["h"][:, :-1])
    for j, k in np.ndindex(len(v), len(a)):
        if y:
            su[j, k] = overlap(x, j, k, y, j, k)
        if j + 1 < len(v):
            sv[j, k] = overlap(x, j, k, x, j + 1, k)
        if k + 1 < len(a):
            sa[j, k] = overlap(x, j, k, x, j, k + 1)
    return dict(
        h=x["h"],
        su=su,
        sv=sv,
        sa=sa,
        xp=x["xp"][0],
        zp=x["zp"][:, 0],
        res=x["res"].max(),
        sigma=x["sigma"].min(),
        gap=x["gap"].min(),
    )


def run(m, workers, dest):
    t = time.monotonic()
    u, v, a = nodes(m)
    folder = dest / f"cache{m}"
    folder.mkdir(parents=True, exist_ok=True)
    dest.mkdir(parents=True, exist_ok=True)
    items = [(i, m, folder) for i in range(len(u))]
    with ProcessPoolExecutor(workers) as pool:
        for i in pool.map(row, items):
            print("FCI", i, len(u), round(time.monotonic() - t, 1), flush=True)
        rows = []
        for values in pool.map(links, items, chunksize=2):
            rows.append(values)
            print("links", len(rows), round(time.monotonic() - t, 1), flush=True)
    data = {k: np.array([r[k] for r in rows if r[k] is not None]) for k in rows[0]}
    for key in ("xp", "zp"):
        print(key, np.unique(np.round(data[key], 7).reshape(-1, 4), axis=0)[:6])
    for key in ("su", "sv", "sa"):
        print(key, np.linalg.svd(data[key], compute_uv=False).min())
    print("Gap", data["gap"].min(), "reference", data["sigma"].min(), "res", data["res"].max())
    np.savez_compressed(dest / f"links{m}.npz", u=u, v=v, a=a, **data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--m", type=int, choices=(2, 3), default=3)
    cli.add_argument("--out", type=Path, default=HERE / "outputs" / "recomputed")
    args = cli.parse_args()
    run(args.m, args.workers, args.out)
