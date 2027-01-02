"""Compute asymmetric BeH2 FCI energies in the y-even singlet sector."""

import os

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path
from time import monotonic

import numpy as np
from pyscf import ao2mo, fci, gto, scf
from scipy.linalg import eigh

from generaldia.beh2_dynamics import MBE, MH
from generaldia.electronic_structure.determinant_frames import _six_electron_singlets, _strings

ALPHA = 2 * MH / (2 * MH + MBE)
E0 = -15.595246751245046
HERE = Path(__file__).resolve().parent
U = np.linspace(0.83, 2.27, 25)
V = np.linspace(0.0, 1.08, 13)
A = np.linspace(0.0, 0.54, 13)


def chars(mask):
    d = [(-1) ** ((s & mask).bit_count()) for s in _strings(7, 3)]
    return np.outer(d, d).ravel()


@lru_cache
def basis():
    idx = np.flatnonzero(chars(1 << 3) > 0)
    q = _six_electron_singlets(7)[idx]
    values, vec = np.linalg.eigh(q @ q.T)
    if abs(values - np.rint(values)).max() > 1e-8:
        raise ValueError("Symmetry")
    return idx, np.ascontiguousarray(vec[:, values > 0.5])


def mol_at(u, v, a):
    atom = [
        (4, [-ALPHA * v, 0, -ALPHA * a]),
        (1, [(1 - ALPHA) * v, 0, (1 - ALPHA) * a - u]),
        (1, [(1 - ALPHA) * v, 0, (1 - ALPHA) * a + u]),
    ]
    return gto.M(atom=atom, basis="sto-3g", unit="Angstrom", spin=0, verbose=0)


def solve(u, v, a, n=2):
    mol = mol_at(u, v, a)
    s = mol.intor_symmetric("int1e_ovlp")
    c = np.eye(7)
    c[5:, 5:] = np.array([[1, 1], [1, -1]]) / np.sqrt(2.0)
    w, t = np.linalg.eigh(c.T @ s @ c)
    if w.min() < 1e-8:
        raise ValueError("AO overlap")
    c = c @ ((t / np.sqrt(w)) @ t.T)
    h = c.T @ scf.hf.get_hcore(mol) @ c
    eri = ao2mo.kernel(mol, c)
    idx, q = basis()
    diag = fci.direct_spin1.make_hdiag(h, eri, 7, (3, 3))
    hd = np.full_like(diag, np.inf)
    hd[idx] = diag[idx]
    addresses, H = fci.direct_spin1.pspace(h, eri, 7, (3, 3), hdiag=hd, np=len(idx))
    order = np.argsort(addresses)
    if not np.array_equal(addresses[order], idx):
        raise ValueError("Sector")
    H = H[np.ix_(order, order)]
    F = q.T @ (H @ q)
    e, R = eigh(F, subset_by_index=(0, n - 1), check_finite=False)
    b = q @ R
    err = np.linalg.norm(H @ b - b * e, axis=0).max()
    if not err < 1e-9:
        raise ValueError("Residual")
    states = np.zeros((n, 1225))
    states[:, idx] = b.T
    return e + mol.energy_nuc() - E0, states.reshape(n, 35, 35), c, mol, err


def sample(point):
    e, _, _, _, err = solve(*point)
    return e[0], e[1] - e[0], err


def run(workers, out):
    out.mkdir(exist_ok=True, parents=True)
    start = monotonic()
    pts = list(product(U, V, A))
    with ProcessPoolExecutor(workers) as pool:
        data = []
        for i, x in enumerate(pool.map(sample, pts, chunksize=5)):
            data.append(x)
            if i % 250 == 0:
                print(i, len(pts), round(monotonic() - start, 2), flush=True)
    e, gap, res = np.asarray(data).reshape((len(U), len(V), len(A), 3)).transpose(3, 0, 1, 2)
    np.savez_compressed(out / "volume.npz", u=U, v=V, a=A, energy=e, gap=gap, residual=res)
    print(e.min(), gap.min(), res.max())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--out", type=Path, default=HERE / "outputs" / "recomputed")
    args = cli.parse_args()
    run(args.workers, args.out)
