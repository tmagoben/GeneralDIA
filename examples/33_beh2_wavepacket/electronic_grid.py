"""Optional reconstruction of the extended two-coordinate FCI grid, in angstrom."""

import os

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from pyscf import ao2mo, fci, gto, scf

from generaldia.electronic_structure.determinant_frames import (
    _solve_six,
    determinant_frame,
)

HERE = Path(__file__).resolve().parent
U = np.round(0.38 + 0.045 * np.arange(73), 10)
V = np.round(0.045 * np.arange(37), 10)


def lowdin(xyz):
    """Use all seven orthogonalized AOs if the RHF orbital iteration stalls."""
    mol = gto.M(
        atom=list(zip([4, 1, 1], xyz, strict=True)),
        unit="Angstrom",
        basis="sto-3g",
        charge=0,
        spin=0,
        verbose=0,
    )
    s, p = np.linalg.eigh(mol.intor_symmetric("int1e_ovlp"))
    if s.min() < 1e-8:
        raise ValueError("singular AO overlap")
    c = (p / np.sqrt(s)) @ p.T
    h = c.T @ scf.hf.get_hcore(mol) @ c
    eri = ao2mo.kernel(mol, c)
    e, z = _solve_six(h, eri, 7, 2, mol.energy_nuc())
    op = fci.direct_spin1.absorb_h1e(h, eri, 7, (3, 3), 0.5)
    res = max(
        np.linalg.norm(
            fci.direct_spin1.contract_2e(op, vec, 7, (3, 3)) - (en - mol.energy_nuc()) * vec
        )
        for vec, en in zip(z, e, strict=True)
    )
    spin = max(abs(fci.spin_op.spin_square0(vec, 7, (3, 3))[0]) for vec in z)
    return e, spin, res


def solve(pair):
    u, v = pair
    xyz = np.array([[0.0, 0.0, 0.0], [v, 0.0, -u], [v, 0.0, u]])
    try:
        frame = determinant_frame([4, 1, 1], xyz, "sto-3g", charge=0, n_states=2)
        e = frame.energies
        spin = np.max(abs(frame.spin_square))
        residual = frame.residuals.max()
        fallback = 0
    except RuntimeError as exc:
        if "RHF" not in str(exc):
            raise
        e, spin, residual = lowdin(xyz)
        fallback = 1
    if not np.isfinite([*e, spin, residual]).all() or max(spin, residual) > 1.0e-7:
        raise ValueError("Spin or residual check failed")
    return [e[0], e[1] - e[0], spin, residual, fallback]


def probe(workers, dest):
    """Direct FCI checks on the displayed rectangle, off the fitting grid."""
    dest.mkdir(exist_ok=True, parents=True)
    r, b = np.meshgrid(np.linspace(1.02, 1.74, 13), np.arange(0.0, 41.0, 5.0), indexing="ij")
    u = r * np.cos(np.deg2rad(b) / 2)
    v = r * np.sin(np.deg2rad(b) / 2)
    points = list(zip(u.ravel(), v.ravel(), strict=True))
    for x, y in points:
        if np.min(abs(U - x)) < 1e-9 and np.min(abs(V - y)) < 1e-9:
            raise ValueError("Test point coincides with a fitting point")
    with ProcessPoolExecutor(workers) as pool:
        direct = np.array(list(pool.map(solve, points)))
    np.savetxt(
        dest / "probes.csv",
        np.column_stack([r.ravel(), b.ravel(), direct[:, :4]]),
        delimiter=",",
        header="R_A,b_deg,energy_Ha,gap_Ha,spin_squared,residual_Ha",
        comments="",
        fmt="%.16g",
    )


def run(workers, dest):
    dest.mkdir(exist_ok=True, parents=True)
    points = [(u, v) for u in U for v in V]
    with ProcessPoolExecutor(workers) as pool:
        data = []
        for k, res in enumerate(pool.map(solve, points, chunksize=2)):
            data.append(res)
            if (k + 1) % 25 == 0:
                print(k + 1, len(points), flush=True)
    values = np.array(data).reshape(len(U), len(V), 5)
    np.savez_compressed(
        dest / "surface.npz",
        u=U,
        v=V,
        energy=values[:, :, 0],
        gap=values[:, :, 1],
        spin=values[:, :, 2],
        residual=values[:, :, 3],
        lowdin=values[:, :, 4].astype(bool),
    )
    print(
        "min gap / max spin / max residual / fallback count",
        values[:, :, 1].min(),
        values[:, :, 2].max(),
        values[:, :, 3].max(),
        values[:, :, 4].sum(),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--out", type=Path, default=HERE / "outputs" / "recomputed")
    cli.add_argument("--probe", action="store_true", help="Recompute the 117 test geometries")
    args = cli.parse_args()
    (probe if args.probe else run)(args.workers, args.out)
