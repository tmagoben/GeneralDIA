"""Independent checks of BeH2 even-even states and their physical links.

Run alongside electronic.py with PySCF and GeneralDIA installed. The reference
diagonalizes the full singlet Hamiltonian in RHF orbitals. Reflection projectors
are applied after diagonalization within complete energy clusters. This route
shares the atomic integrals and the spin-zero projector with the sector solver.
"""

import argparse
import json
from dataclasses import replace
from itertools import pairwise, product
from pathlib import Path

import numpy as np
from electronic import E0, solve
from pyscf import ao2mo, fci, gto, scf
from scipy.optimize import brentq

from generaldia.beh2_dynamics import EV, MBE, MH
from generaldia.electronic_structure.determinant_frames import determinant_frame
from generaldia.electronic_structure.determinant_overlaps import determinant_overlap

POINTS = [
    (1.20, -0.65),
    (1.20, 0.0),
    (1.35, 0.0),
    (1.35, 0.047),
    (1.60, 0.10),
    (1.65, -0.28),
    (1.75, 0.0),
    (1.80, 0.04),
    (1.90, 0.0),
    (2.20, 0.0),
    (2.20, 0.15),
    (2.50, 0.30),
    (2.80, -0.65),
    (2.80, 0.0),
    (2.80, 0.65),
    (1.14, -1.28),
    (1.14, 1.28),
    (3.38, -1.28),
    (3.38, 1.28),
]
N = 3
NE = (3, 3)
DEGEN = 1e-9


def rotate(roots, rotation):
    """Use PySCF's orbital transformation independently of the production minors."""
    return np.stack([fci.addons.transform_ci(c, NE, rotation).ravel() for c in roots])


def geometry(u, v):
    xyz = np.array([[0.0, 0, 0], [v, 0, -u], [v, 0, u]])
    return xyz - np.average(xyz, axis=0, weights=[MBE, MH, MH])


def projected_reference(u, v):
    frame = determinant_frame([4, 1, 1], geometry(u, v), "sto-3g", charge=0, n_states=18)
    y = np.eye(7)
    y[3, 3] = -1
    z = np.eye(7)
    z[4, 4] = -1
    z[[5, 6]] = z[[6, 5]]
    # The full singlet calculation retains every spatial representation.
    # Reflect in AO space, then project in the RHF basis with PySCF.
    metric = frame.mo.T @ frame.mol.intor_symmetric("int1e_ovlp")
    rot_y = metric @ y @ frame.mo
    rot_z = metric @ z @ frame.mo
    e = frame.energies
    groups = np.split(np.arange(len(e)), np.flatnonzero(np.diff(e) > DEGEN) + 1)
    energies, vectors = [], []
    for ids in groups[:-1]:  # discard a potentially incomplete last cluster
        states = frame.roots[ids]
        flat = states.reshape(len(ids), -1)
        py = 0.5 * (np.eye(len(ids)) + rotate(states, rot_y) @ flat.T)
        pz = 0.5 * (np.eye(len(ids)) + rotate(states, rot_z) @ flat.T)
        proj = py @ pz
        vals, vec = np.linalg.eigh((proj + proj.T) / 2)
        if np.max(np.minimum(abs(vals), abs(vals - 1))) > 1e-8:
            raise RuntimeError("reflection projector is unresolved")
        keep = vec[:, vals > 0.5]
        if keep.shape[1]:
            # Recover close but distinct energies even near a crossing.
            eh, v = np.linalg.eigh(keep.T @ (e[ids, None] * keep))
            energies.extend(eh)
            vectors.extend((keep @ v).T @ flat)
        if len(energies) >= N:
            break
    if len(energies) != N:
        raise RuntimeError("reference manifold is incomplete or its boundary is degenerate")
    return replace(
        frame,
        roots=np.array(vectors).reshape(N, 35, 35),
        energies=np.array(energies),
        residuals=np.full(N, np.nan),
        spin_square=np.full(N, np.nan),
    )


def sector_check(u, v):
    ref = projected_reference(u, v)
    energies, roots, mo, _ = solve(u, v, n=N)
    mol = ref.mol
    # Re-evaluate residuals on all 1,225 determinants, without symmetry projection.
    h1 = mo.T @ scf.hf.get_hcore(mol) @ mo
    h2 = ao2mo.kernel(mol, mo)
    op = fci.direct_spin1.absorb_h1e(h1, h2, 7, NE, 0.5)
    energies = energies + E0
    residuals = np.array(
        [
            np.linalg.norm(fci.direct_spin1.contract_2e(op, q, 7, NE) - q * (e - mol.energy_nuc()))
            for e, q in zip(energies, roots, strict=True)
        ]
    )
    spin = np.array([fci.spin_op.spin_square0(q, 7, NE)[0] for q in roots])
    sector = replace(
        ref, energies=energies, mo=mo, roots=roots, spin_square=spin, residuals=residuals
    )
    transform = mo.T @ mol.intor_symmetric("int1e_ovlp") @ ref.mo
    actual = rotate(roots, transform)
    reference = ref.roots.reshape(N, -1)
    align = np.zeros((N, N))
    for ids in np.split(np.arange(N), np.flatnonzero(np.diff(ref.energies) > DEGEN) + 1):
        left, _, right = np.linalg.svd(actual[ids] @ reference[ids].T)
        align[np.ix_(ids, ids)] = left @ right
    errors = {
        "energy_ha": np.max(abs(energies - ref.energies)),
        "full_residual_ha": np.max(residuals),
        "spin_squared": np.max(abs(spin)),
        "aligned_vector_norm": np.max(np.linalg.norm(actual - align @ reference, axis=1)),
        "singular_value_error": np.max(
            abs(np.linalg.svd(actual @ reference.T, compute_uv=False) - 1)
        ),
    }
    return ref, sector, align, errors


def signed_gap(u):
    """At linearity the two excited levels have opposite x parity.

    In their two-state span Tr[X(H - mean_energy)] is continuous through
    the degeneracy, even when diagonalization mixes degenerate eigenvectors.
    """
    f = projected_reference(u, 0.0)
    energies, roots, mo, mol = f.energies, f.roots, f.mo, f.mol
    x = np.eye(7)
    x[2, 2] = -1
    s = mo.T @ mol.intor_symmetric("int1e_ovlp") @ x @ mo
    reflection = rotate(roots[1:], s) @ roots[1:].reshape(2, -1).T
    np.testing.assert_allclose(np.linalg.eigvalsh(reflection), [-1, 1], rtol=0, atol=1e-9)
    return np.diag(reflection) @ (energies[1:] - energies[1:].mean())


def cross_overlap(a, b):
    s = a.mo.T @ gto.intor_cross("int1e_ovlp", a.mol, b.mol) @ b.mo
    return rotate(a.roots, s) @ b.roots.reshape(N, -1).T


def berry_loop(center, expected, radius=0.04):
    """Sign of the closed product of *individual* adiabatic overlaps.

    The reference states use energy ordering within the even-even sector.
    The local full-frame singular values and the individual diagonal
    overlaps must both be large. A second loop excludes the crossing.
    """
    angles = 2 * np.pi * np.arange(32) / 32
    frames = [projected_reference(center + radius * np.cos(a), radius * np.sin(a)) for a in angles]
    info = {
        "center_u_A": float(center),
        "radius_A": float(radius),
        "min_excited_gap_eV": float(EV * min(f.energies[2] - f.energies[1] for f in frames)),
    }
    for stride in (1, 2):
        points = frames[::stride]
        links = np.stack([cross_overlap(a, b) for a, b in pairwise([*points, points[0]])])
        diag = np.diagonal(links, axis1=1, axis2=2)
        signs = np.prod(np.sign(diag), axis=0)
        least = float(np.min(np.linalg.svd(links, compute_uv=False)))
        if (
            info["min_excited_gap_eV"] < 0.05
            or not np.array_equal(signs, expected)
            or np.min(abs(diag)) < 0.85
            or least < 0.99
        ):
            raise RuntimeError(f"Closed-loop check failed {signs} at {center}")
        info[str(len(points))] = {
            "signs": signs.astype(int).tolist(),
            "min_link_singular": least,
            "min_abs_single_overlap": float(np.min(abs(diag))),
        }
    return info


def slopes(seam, h):
    """Symmetric mean of the two one-sided gap slopes in each coordinate."""
    slopes = {}
    for name, (x, y) in {"u": (h, 0), "v": (0, h)}.items():
        gaps = [np.diff(projected_reference(seam + s * x, s * y).energies)[1] for s in (-1, 1)]
        slopes[name] = float(EV * np.mean(gaps) / h)
    return slopes


def grid_check(path, cache):
    """Test the NPZ links on a closed rectangle crossing both signs of v.

    Nondegenerate real eigenvectors on this loop differ only by signs.
    Determine signs at all sites from the diagonals, enforce closure,
    then check every signed off-diagonal entry against independent overlaps.
    """
    with np.load(path, allow_pickle=False) as data:
        u, v = data["u"], data["v"]
        e = data["e"][..., :N] + E0
        su, sv = data["su"], data["sv"]

    def bounds(x, a, b):
        indices = np.argmin(abs(x[:, None] - [a, b]), axis=0)
        np.testing.assert_allclose(x[indices], [a, b], atol=1e-10, rtol=0)
        return indices

    i0, i1 = bounds(u, 1.78, 1.86)
    j0, j1 = bounds(v, -0.04, 0.04)
    nodes = (
        [(i, j0) for i in range(i0, i1)]
        + [(i1, j) for j in range(j0, j1)]
        + [(i, j1) for i in range(i1, i0, -1)]
        + [(i0, j) for j in range(j1, j0, -1)]
    )
    actual = np.concatenate(
        (
            su[i0:i1, j0],
            sv[i1, j0:j1],
            su[i0:i1, j1][::-1].transpose(0, 2, 1),
            sv[i0, j0:j1][::-1].transpose(0, 2, 1),
        )
    )
    frames = []
    for i, j in nodes:
        key = round(float(u[i]), 10), round(float(v[j]), 10)
        if key not in cache:
            cache[key] = projected_reference(*key)
        frames.append(cache[key])
    energy_error = max(
        np.max(abs(f.energies - e[node])) for f, node in zip(frames, nodes, strict=True)
    )
    refs = np.stack([cross_overlap(a, b) for a, b in pairwise([*frames, frames[0]])])
    da = np.diagonal(actual, axis1=1, axis2=2)
    dr = np.diagonal(refs, axis1=1, axis2=2)
    signs = np.prod(np.sign(da), axis=0)
    if not np.array_equal(signs, [1, -1, -1]) or np.min(abs(dr)) < 0.85:
        raise ValueError("Invalid single-sheet loop on exported grid")
    relative = np.cumprod(np.vstack([np.ones(N), np.sign(da * dr)]), axis=0)
    if not np.array_equal(relative[-1], np.ones(N)):
        raise ValueError("Stored and physical loop signs disagree")
    best = np.inf
    for start in product([1, -1], repeat=N):
        d = relative * start
        best = min(best, np.max(abs(actual - d[:-1, :, None] * refs * d[1:, None, :])))
    if not np.isfinite([energy_error, best]).all() or max(energy_error, best) > 1e-8:
        raise ValueError("Grid energies or physical links differ from direct FCI")
    return {
        "links": len(nodes),
        "signs": signs.astype(int).tolist(),
        "min_singular": float(np.linalg.svd(actual, compute_uv=False).min()),
        "energy_error_ha": float(energy_error),
        "max_signed_entry_error": float(best),
    }


def check(grids=()):
    seam = brentq(signed_gap, 1.80, 1.85, xtol=1e-13)
    sample = [*POINTS, (seam, 0.0)]
    checks = [sector_check(u, v) for u, v in sample]
    errors = {key: max(x[-1][key] for x in checks) for key in checks[0][-1]}
    links = []
    for left, right in pairwise(checks):
        r, s, a, _ = left
        t, w, b, _ = right
        links.append(np.max(abs(determinant_overlap(s, w) - a @ cross_overlap(r, t) @ b.T)))
    errors["entrywise_overlap"] = max(links)
    if not np.isfinite(list(errors.values())).all() or max(errors.values()) > 1e-8:
        raise RuntimeError(f"Verification failed {errors}")
    cache = {}
    return {
        "grids": {p.name: grid_check(p, cache) for p in grids},
        "points_A": sample,
        "checked_points": len(checks),
        "checked_links": len(links),
        "seam_u_A": float(seam),
        "seam_excited_gap_ha": float(abs(np.diff(checks[-1][0].energies)[-1])),
        "seam_excitation_eV": float(EV * np.diff(checks[-1][0].energies)[0]),
        "seam_energy_above_min_eV": float(EV * (checks[-1][0].energies[1] - E0)),
        "mean_gap_slopes_eV_per_A": {str(h): slopes(seam, h) for h in (0.001, 0.0005)},
        "enclosing_loop": berry_loop(seam, [1, -1, -1]),
        "offset_control": berry_loop(seam + 0.12, [1, 1, 1]),
        "max_errors": {k: float(v) for k, v in errors.items()},
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--grids", type=Path, nargs="+", default=[])
    args = cli.parse_args()
    result = json.dumps(check(args.grids), indent=2, allow_nan=False)
    print(result)
    if args.out is not None:
        args.out.write_text(result + "\n", encoding="utf-8")
