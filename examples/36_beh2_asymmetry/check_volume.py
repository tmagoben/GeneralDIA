"""Held-out full singlet calculations for the 3D ground-state interpolant."""

import os

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from build_volume import E0, HERE, solve
from propagate import surface
from pyscf import ao2mo, gto, scf
from scipy.stats import qmc

from generaldia.beh2_dynamics import EV
from generaldia.electronic_structure.determinant_frames import _solve_six


def verify(item):
    u, v, a, group = item
    # Independent lab origin, hydrogen order and unrestricted spatial symmetry.
    mol = gto.M(
        atom=[(4, [0.0, 0.0, 0.0]), (1, [v, 0.0, a + u]), (1, [v, 0.0, a - u])],
        basis="sto-3g",
        unit="Angstrom",
        spin=0,
        verbose=0,
    )
    vals, q = np.linalg.eigh(mol.intor_symmetric("int1e_ovlp"))
    if vals.min() < 1e-8:
        raise ValueError("Singular AO overlap")
    c = q / np.sqrt(vals)
    h = c.T @ scf.hf.get_hcore(mol) @ c
    e, _ = _solve_six(h, ao2mo.kernel(mol, c), 7, 2, mol.energy_nuc())
    ref = e[0] - E0
    direct = solve(u, v, a)[0][0]
    fit = surface([u], [v], [a]).item()
    cubic = surface([u], [v], [a], k=3).item()
    return dict(
        region=group,
        u_A=u,
        v_A=v,
        a_A=a,
        full_Eh=ref,
        full_gap_eV=(e[1] - e[0]) * EV,
        sector_error_eV=abs(ref - direct) * EV,
        quintic_error_eV=abs(fit - ref) * EV,
        cubic_error_eV=abs(cubic - ref) * EV,
    )


def points():
    pts = []
    for key, n, lo, hi in [
        ("packet", 6, [1.03, -0.65, -0.32], [1.70, 0.65, 0.32]),
        ("box", 5, [0.83, -1.08, -0.54], [2.27, 1.08, 0.54]),
    ]:
        x = qmc.Sobol(d=3, scramble=True, seed=104 + n).random_base2(n)
        pts.extend([(*xyz, key) for xyz in qmc.scale(x, lo, hi)])
    pts.extend(
        [
            (*xyz, "symmetry")
            for xyz in product([1.3164790034, 1.4223], [0.172, -0.172], [0.085, -0.085])
        ]
    )
    return pts


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    out = HERE / "outputs"
    out.mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(verify, points(), chunksize=2))
    with (out / "probes.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for key in ("box", "packet", "symmetry"):
        print(
            key,
            [
                (name, max(r[name] for r in rows if r["region"] == key))
                for name in ("sector_error_eV", "quintic_error_eV", "cubic_error_eV")
            ],
        )
