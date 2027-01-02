"""Direct local FCI energies, link magnitudes and sampled outer checks."""

import os

if __name__ == "__main__":
    for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
        os.environ[key] = "1"

import argparse
import time
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CI = 1.8210298727888907


def build(base, d, out, shifted=False):
    from pyscf import gto

    from generaldia.electronic_structure.determinant_overlaps import _exterior

    start = time.monotonic()
    offset = 0.25 if shifted else 0.5
    suffix = "_shift" if shifted else ""
    spec = spec_from_file_location("dev22_electron", base / "electronic.py")
    ref = module_from_spec(spec)
    spec.loader.exec_module(ref)
    h = 0.02 / d
    n = round(0.12 / h)
    max_err = 0

    @lru_cache(maxsize=600)
    def site(i, j):
        nonlocal max_err
        u, v = CI + (i + offset) * h, (j + 0.5) * h
        if j < 0:
            e, r, c, _ = site(i, -j - 1)
            c = np.diag([1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0]) @ c
        else:
            e0, r0, c, err = ref.solve(u, v, n=3)
            e, r = e0[1], r0[1]
            max_err = max(max_err, err)
            if not e0[0] < e0[1] < e0[2]:
                raise ValueError("Degenerate node")
        return e, r, c, ref.mol_at(u, v)

    def overlap(i, j, k, col):
        _, a, c, p = site(i, j)
        _, b, f, q = site(k, col)
        mat = c.T @ gto.intor_cross("int1e_ovlp", p, q) @ f
        transform = _exterior(mat, 3)
        return (a * (transform @ b @ transform.T)).sum()

    e = np.empty((2 * n + 2, n + 1))
    su = np.empty((2 * n + 1, n + 1))
    sv = np.empty((2 * n + 2, n + 1))
    for row, i in enumerate(range(-n - 1, n + 1)):
        for j in range(n + 1):
            e[row, j] = site(i, j)[0]
            if i < n:
                su[row, j] = overlap(i, j, i + 1, j)
            sv[row, j] = overlap(i, j - 1, i, j)
    e = np.c_[e[:, ::-1], e]
    su = np.c_[su[:, ::-1], su]
    sv = np.c_[sv[:, :0:-1], sv]
    loops = np.sign(su[:, :-1] * su[:, 1:] * sv[:-1] * sv[1:])
    np.testing.assert_array_equal(np.argwhere(loops < 0), [[n, n]])
    print(d, "patch", e.shape, round(time.monotonic() - start, 1), flush=True)
    rng = np.random.default_rng(190)
    probes = []
    # Points near the patch interface and across the outgoing packet.
    for r in (0.125, 0.14, 0.17, 0.23, 0.32, 0.46, 0.56):
        for theta in np.arange(12) * np.pi / 12 + rng.uniform(0.02, 0.12):
            radius = r / max(abs(np.cos(theta)), abs(np.sin(theta)))
            i, j = np.floor([radius * np.cos(theta) / h, radius * np.sin(theta) / h]).astype(int)
            probes.append(
                (
                    i,
                    j,
                    site(i, j)[0],
                    overlap(i, j, i - 1, j),
                    overlap(i, j, i + 1, j),
                    overlap(i, j, i, j - 1),
                    overlap(i, j, i, j + 1),
                )
            )
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        out / f"patch{d}{suffix}.npz",
        h=h,
        energy=e,
        su=su,
        sv=sv,
        samples=probes,
        residual=max_err,
    )
    print(d, "done", max_err, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, default=HERE.parents[1] / "34_beh2_multistate")
    cli.add_argument("--out", type=Path, default=HERE / "outputs")
    cli.add_argument("--divisor", type=int, choices=(3, 4), nargs="+", default=[4, 3])
    cli.add_argument("--shifted", action="store_true")
    args = cli.parse_args()
    for d in args.divisor:
        build(args.base, d, args.out, args.shifted)
