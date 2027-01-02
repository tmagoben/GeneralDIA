"""Five-singlet geometry and transport audit for the BeH2 stretching and bending plane.

Use python frames.py for an offline audit. Add --rebuild for direct PySCF FCI.
All coordinates are center-of-mass fixed. Lengths are in angstrom, angles in degrees,
and energies in hartree, including nuclear repulsion.
"""

import os

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.interpolate import make_interp_spline

HERE = Path(__file__).resolve().parent
REFERENCE = (1.33, 0.0)
RECT = {"core": (1.21, 1.45, 24.0), "display": (1.02, 1.74, 40.0)}
RGRID = np.linspace(1.02, 1.74, 13)
BGRID = np.linspace(-40.0, 40.0, 17)
FLOOR = 0.85
K = 5
EV = 27.21138624598


def point(r, b):
    return (round(float(r), 10), round(float(b), 10))


def grid(rs, bs):
    return [point(r, b) for r in rs for b in bs]


def probes(lo, hi, half):
    """Four diagonal directions, at ten signed positions per direction."""
    directions = ((1.0, 0.61), (0.71, 1.0), (1.0, -0.95), (0.93, -1.0))
    radii = (0.137, 0.359, 0.597, 0.843, 0.989)
    return [
        point((lo + hi) / 2 + (hi - lo) * x * t * sgn / 2, half * y * t * sgn)
        for x, y in directions
        for t in radii
        for sgn in (-1, 1)
    ]


def loop(lo, hi, half, m=32):
    """Counterclockwise boundary in (R,b), from (lo,0) into positive bends."""
    r, b = np.linspace(lo, hi, m + 1), np.linspace(0.0, half, m + 1)
    return grid(r[:-1], [0.0]) + grid([hi], b[:-1]) + grid(r[:0:-1], [half]) + grid([lo], b[:0:-1])


def uv(q):
    r, b = np.moveaxis(np.asarray(q, dtype=float), -1, 0)
    a = np.deg2rad(b) / 2
    return np.stack((r * np.cos(a), r * np.sin(a)), axis=-1)


def design():
    train = grid(RGRID, BGRID)
    core = grid(np.linspace(1.21, 1.45, 5), np.linspace(-24.0, 24.0, 5))
    landmarks = grid([1.08, 1.38, 1.68], [-30.0, -15.0, 0.0, 15.0, 30.0])
    targets = {name: probes(*arg) for name, arg in RECT.items()}
    perimeters = {name: loop(*arg) for name, arg in RECT.items()}
    base = train + core + [item for cycle in perimeters.values() for item in cycle]
    fresh = [item for group in targets.values() for item in group]
    if set(base).intersection(fresh) or len(fresh) != len(set(fresh)):
        raise ValueError("A mixed test point has been reused")
    if not set(landmarks).issubset(train):
        raise ValueError("A local anchor is not a training point")
    coords = list(dict.fromkeys(base + fresh))
    rows = {pt: n for n, pt in enumerate(coords)}

    def idx(points):
        return np.array([rows[q] for q in points], dtype=int)

    # Choose once from geometry. No physical overlap is used in this assignment.
    distances = np.linalg.norm(uv(coords)[:, None] - uv(landmarks)[None, :], axis=-1)
    near = idx(landmarks)[np.argmin(np.round(distances, 12), axis=1)]
    return (
        np.asarray(coords),
        rows[REFERENCE],
        near,
        idx(train),
        idx(core),
        {k: idx(p) for k, p in targets.items()},
        {k: idx(p) for k, p in perimeters.items()},
    )


def solve(q):
    from generaldia.beh2_dynamics import MBE, MH
    from generaldia.electronic_structure.determinant_frames import determinant_frame

    alpha = 2 * MH / (2 * MH + MBE)
    u, v = uv(q)
    xyz = [[-alpha * v, 0.0, 0.0], [(1 - alpha) * v, 0.0, -u], [(1 - alpha) * v, 0.0, u]]
    return determinant_frame([4, 1, 1], xyz, "sto-3g", charge=0, n_states=7)


def sample(path, workers):
    from generaldia.electronic_structure.determinant_overlaps import determinant_overlap

    q, ref, near, _, _, _, cycles = design()
    with ProcessPoolExecutor(workers) as pool:
        frames = []
        for i, f in enumerate(pool.map(solve, q, chunksize=2)):
            frames.append(f)
            if i % 25 == 0:
                print(i + 1, len(q), flush=True)

    def overlap(i, j):
        return determinant_overlap(frames[i], frames[j])[:K, :K]

    data = dict(
        coordinates=q,
        energies=[f.energies for f in frames],
        spin=[max(abs(f.spin_square)) for f in frames],
        residual=[max(f.residuals) for f in frames],
        nearest=near,
        single=[overlap(ref, i) for i in range(len(q))],
        local=[overlap(j, i) for i, j in enumerate(near)],
    )
    for name, ids in cycles.items():
        for m in (2, 4, 8, 16, 32):
            loop_ids = ids[:: 32 // m]
            data[f"{name}_{m}"] = [
                overlap(i, j) for i, j in zip(loop_ids, np.roll(loop_ids, -1), strict=True)
            ]
    np.savez_compressed(path, **data)


def polar(overlaps):
    u, s, vt = np.linalg.svd(overlaps)
    if s.max() > 1.000000001 or s.min() < 1e-10:
        raise ValueError("Noncontractive or singular FCI overlap")
    return u @ vt, s[..., -1]


def tensor(values, test):
    """Evaluate one degree-five tensor interpolant on mixed points."""
    a = values.reshape(len(RGRID), len(BGRID), K, K)
    r = make_interp_spline(RGRID, np.eye(len(RGRID)), k=5)(test[:, 0])
    b = make_interp_spline(BGRID, np.eye(len(BGRID)), k=5)(test[:, 1])
    weights = (r[:, :, None] * b[:, None, :]).reshape(len(test), -1)
    return (weights @ a.reshape(len(values), -1)).reshape(len(test), K, K)


def spectral(a):
    return np.linalg.norm(a, ord=2, axis=(-2, -1))


def angles(w):
    return np.sort(np.angle(np.linalg.eigvals(w)))


def product(q):
    w = np.eye(K)
    for p in q:
        w = w @ p
    return w


def occupancy(proj, history, series):
    """Estimate old single-anchor coverage in the dev21 state. Clip each cell at chart edges."""
    psi = np.load(history, allow_pickle=False, mmap_mode="r")
    if psi.shape != (501, 215, 215) or psi.dtype != np.complex128:
        raise ValueError("Expected the 501 native dev21 complex128 snapshots")
    v = np.linspace(-1.62, 1.62, 217)[1:-1]
    u = v + 2.0
    lo, hi, limit = RECT["display"]

    def masks(n):
        coverage = np.zeros((215, 215, 3))
        delta = ((np.arange(n) + 0.5) / n - 0.5) * 0.015
        for x in delta:
            for y in delta:
                r = np.hypot(u[:, None] + x, v[None, :] + y)
                b = 2 * np.rad2deg(np.arctan2(v[None, :] + y, u[:, None] + x))
                inside = (r >= lo) & (r <= hi) & (abs(b) <= limit)
                query = np.column_stack((r[inside], b[inside]))
                svmin = np.linalg.eigvalsh(tensor(proj, query))[:, 0]
                coverage[inside, 0] += 1
                coverage[inside, 1] += svmin < FLOOR
                coverage[inside, 2] += abs(svmin - FLOOR) < 1e-5
        return coverage / n**2

    weights = np.concatenate([masks(12), masks(6)], axis=-1)
    mass = np.array([np.einsum("ij,ijk->k", abs(x) ** 2, weights) for x in psi])
    norms = np.array([np.sum(abs(x) ** 2) for x in psi])
    if not np.allclose(norms, 1.0, rtol=0.0, atol=1.0e-8):
        raise ValueError("Invalid state history")
    if series is not None:
        np.savetxt(
            series,
            np.column_stack((0.16 * np.arange(len(mass)), mass[:, 1], 1.0 - mass[:, 0])),
            delimiter=",",
            header="time_fs,weak_mass,outside_mass",
            comments="",
            fmt="%.14g",
        )
    return dict(
        weak_mass_initial=float(mass[0, 1]),
        weak_mass_max=float(mass[:, 1].max()),
        weak_mass_max_time_fs=float(np.argmax(mass[:, 1]) * 0.16),
        outside_mass_max=float(1.0 - mass[:, 0].min()),
        weak_mass_mean_over_samples=float(mass[:, 1].mean()),
        near_floor_mass_max=float(mass[:, 2].max()),
        weak_mass_subcell_difference_max=float(abs(mass[:, 1] - mass[:, 4]).max()),
    )


def run(data, history=None, series=None):
    q, ref, near, train, core, tests, cycles = design()
    n = len(q)
    arrays = {}
    shapes = dict(
        coordinates=(n, 2),
        energies=(n, 7),
        spin=(n,),
        residual=(n,),
        single=(n, K, K),
        local=(n, K, K),
        nearest=(n,),
    )
    for name in cycles:
        for m in (2, 4, 8, 16, 32):
            shapes[f"{name}_{m}"] = (4 * m, K, K)
    for k, shape in shapes.items():
        a = data[k]
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f"Invalid {k}")
        arrays[k] = a
    if not np.array_equal(arrays["coordinates"], q) or not np.array_equal(near, arrays["nearest"]):
        raise ValueError("Design mismatch")
    e = arrays["energies"]
    if np.diff(e, axis=1).min() < -1.0e-10:
        raise ValueError("Unsorted energies")
    res, spin = abs(arrays["residual"]).max(), abs(arrays["spin"]).max()
    if max(res, spin) > 1e-7:
        raise ValueError("Invalid FCI residual or spin")
    s = arrays["single"]
    np.testing.assert_allclose(s[ref], np.eye(K), atol=1.0e-9, rtol=0.0)
    qmat, sv = polar(s)
    _, lsv = polar(arrays["local"])
    et = np.eye(K) * e[:, :K, None]
    qt = qmat.transpose(0, 2, 1)
    h = qmat @ et @ qt
    proj = s @ qt
    np.testing.assert_allclose(proj, proj.transpose(0, 2, 1), rtol=0.0, atol=1e-10)
    rng = np.random.default_rng(4217)
    random_g = np.linalg.qr(rng.standard_normal((n, K, K)))[0]
    # Rotate both ket basis and its Hamiltonian. Keep the common bra frame fixed.
    gq, _ = polar(s @ random_g)
    gh = gq @ random_g.transpose(0, 2, 1) @ et @ random_g @ gq.transpose(0, 2, 1)
    gauge_error = spectral(gh - h).max()
    if gauge_error > 1.0e-10:
        raise ValueError("Gauge invariance check failed")

    def group(idx):
        gap12, gap56 = e[idx, 1] - e[idx, 0], e[idx, 5] - e[idx, 4]
        return dict(
            count=len(idx),
            min_gap12_Ha=float(gap12.min()),
            min_gap56_Ha=float(gap56.min()),
            min_single_sv=float(sv[idx].min()),
            min_single_at=q[idx[sv[idx].argmin()]].tolist(),
            min_local_sv=float(lsv[idx].min()),
            min_local_at=q[idx[lsv[idx].argmin()]].tolist(),
            single_misses=int(np.sum(sv[idx] < FLOOR)),
            local_misses=int(np.sum(lsv[idx] < FLOOR)),
            separated=bool(min(gap12.min(), gap56.min()) > 0.001),
        )

    report = dict(
        residual_max_Ha=float(res),
        spin_max=float(spin),
        gauge_error_Ha=float(gauge_error),
        all_points=group(np.arange(n)),
        training=group(train),
        core_grid=group(core),
        mixed={},
        loops={},
    )
    for name, idx in tests.items():
        hp = tensor(h[train], q[idx])
        sp = tensor(proj[train], q[idx])
        scored = group(idx)
        scored.update(
            max_H_error_eV=float(EV * spectral(hp - h[idx]).max()),
            max_energy_error_eV=float(EV * abs(np.linalg.eigvalsh(hp) - e[idx, :K]).max()),
            max_projection_factor_error=float(spectral(sp - proj[idx]).max()),
            max_sv_error=float(abs(np.linalg.eigvalsh(sp)[:, 0] - sv[idx]).max()),
        )
        report["mixed"][name] = scored
    for name, ids in cycles.items():
        details = {}
        for m in (2, 4, 8, 16, 32):
            blocks = arrays[f"{name}_{m}"]
            u, smin = polar(blocks)
            w = product(u)
            basis = random_g[ids[:: 32 // m]]
            up, _ = polar(basis.transpose(0, 2, 1) @ blocks @ np.roll(basis, -1, axis=0))
            wg = product(up)
            err = spectral(wg - basis[0].T @ w @ basis[0])
            reversed_w = product(u[::-1].transpose(0, 2, 1))
            np.testing.assert_allclose(reversed_w, w.T, rtol=0.0, atol=1e-10)
            if err > 1.0e-10:
                raise ValueError("Loop covariance check failed")
            details[str(m)] = dict(
                edges=4 * m,
                min_edge_sv=float(smin.min()),
                max_abs_phase_rad=float(abs(angles(w)).max()),
                angle_spectrum_rad=angles(w).tolist(),
                F_norm_minus_I=float(np.linalg.norm(w - np.eye(K))),
                rotation_determinant=float(np.linalg.det(w)),
                gauge_error=float(err),
            )
        report["loops"][name] = details
    if history is not None:
        report["dev21"] = occupancy(proj[train], history, series)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=HERE / "frame_data.npz")
    cli.add_argument("--rebuild", action="store_true")
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--history", type=Path, help="Optional dev21 main_psi.npy file")
    cli.add_argument("--series", type=Path, help="Optional CSV output from --history")
    args = cli.parse_args()
    if args.series and not args.history:
        cli.error("--series requires --history")
    if args.rebuild:
        sample(args.data, args.workers)
    with np.load(args.data, allow_pickle=False) as archive:
        result = run(archive, args.history, args.series)
    output = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)
