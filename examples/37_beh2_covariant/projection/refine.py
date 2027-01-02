"""Adiabatic populations from fixed terminal wavefunctions, with two quadrature families."""

import os

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.fft import dctn, dstn
from scipy.interpolate import make_interp_spline

HERE = Path(__file__).resolve().parent
BOUNDS = ((1.38, 2.22), (-0.48, 0.48), (-0.48, 0.48))
MESHES = (
    (84, 96, 96),
    (168, 192, 96),
    (224, 256, 96),
    (336, 384, 96),
    (336, 384, 128),
    (448, 512, 128),
    (672, 768, 128),
)
BANDS = (83, 95, 95)  # number of retained cosine modes, including the constant
EV = 27.21138624598


def nodes(grid, mid):
    return tuple(
        np.linspace(lo, hi, n + 1)[:-1] + (hi - lo) / (2 * n) if mid else np.linspace(lo, hi, n + 1)
        for n, (lo, hi) in zip(grid, BOUNDS, strict=True)
    )


def reference(path):
    """Load the dev24 pair in its smooth, odd-then-even reference chart."""
    with np.load(path / "data" / "pair.npz", allow_pickle=False) as z:
        u, v, a = (z[k] for k in ("u", "v", "a"))
        raw = z["fields"][..., 0, :3]
    if not np.isfinite(raw).all() or raw.shape != (len(u), len(v), len(a), 3):
        raise ValueError("Bad dev24 reference")
    f = np.stack([0.5 * (raw[..., 0] - raw[..., 1]), raw[..., 2]], axis=0)
    f = np.pad(f, ((0, 0), (0, 0), (len(v) - 1, 0), (len(a) - 1, 0)), mode="reflect")
    f[1, :, : len(v) - 1] *= -1
    return (u, np.r_[-v[:0:-1], v], np.r_[-a[:0:-1], a]), f


def slices(ref, axes, block=4):
    xyz, field = ref
    m = []
    for x, t in zip(xyz, axes, strict=True):
        if x[0] > min(t) or x[-1] < max(t):
            raise ValueError("Projector extrapolation")
        m.append(make_interp_spline(x, np.eye(len(x)), k=5)(t))
    for start in range(0, len(axes[2]), block):
        sl = slice(start, start + block)
        # Interpolate the small signed matrix elements before normalizing.
        arr = np.einsum("xyza,ka->xkyz", field, m[2][sl], optimize=True)
        arr = np.einsum("xkyz,iy->xkiz", arr, m[0], optimize=True)
        yield sl, arr @ m[1].T


def direction(terms):
    gap = np.hypot(*terms)
    if not gap.min() > 1e-12:
        raise ValueError("Projector sampled on a degeneracy")
    return terms / gap


def moments(x, y):
    return np.stack([0.5 * (abs(x) ** 2 - abs(y) ** 2), x.real * y.real + x.imag * y.imag])


def spectrum(pair, bands=BANDS):
    """Exact finite cosine spectrum of both real quadratic pair observables."""
    size = np.array(pair.shape[1:]) + 1
    if pair.shape[0] != 2 or np.any(2 * size - 1 > bands):
        raise ValueError("Unexpected channel count or insufficient cosine bandwidth")
    coeff = dstn(pair, type=1, norm="ortho", axes=(1, 2, 3), workers=1)
    # The last DST-III input must be zero so all nonzero modes share one normalization.
    samples = dstn(coeff, type=3, norm="ortho", axes=(1, 2, 3), s=bands, workers=1)
    np.testing.assert_allclose(
        np.sum(abs(samples) ** 2), np.sum(abs(pair) ** 2), atol=2e-12, rtol=0
    )
    return dctn(moments(*samples), type=2, norm="ortho", axes=(1, 2, 3), workers=1) * np.sqrt(
        np.prod(bands)
    )


def kernel(ref, grid, mid, bands=BANDS):
    """Transform the two projector components once for all terminal states."""
    if min(np.array(grid) - bands) < 0:
        raise ValueError("Insufficient quadrature")
    q = nodes(grid, mid)
    kind = 2 if mid else 1
    w = np.empty((2, len(q[2]), bands[0], bands[1]))
    for sl, terms in slices(ref, q):
        r = direction(terms)
        if not mid:
            # The sine wavefunction is exactly zero at either wall.
            r[:, :, [0, -1], :] = 0
            r[:, :, :, [0, -1]] = 0
        block = dctn(r, type=kind, norm="ortho", axes=(2, 3), workers=1, overwrite_x=True)
        w[:, sl] = block[:, :, : bands[0], : bands[1]]
    if not mid:
        w[:, [0, -1]] = 0
    c = dctn(w, type=kind, norm="ortho", axes=(1,), workers=1, overwrite_x=True)
    return c[:, : bands[2]].transpose(0, 2, 3, 1) / np.sqrt(np.prod(grid))


def load_links(path, grid):
    m = grid[0] // 14
    if grid != (14 * m, 16 * m, 16 * m):
        raise ValueError("Unrecognized electronic mesh")
    with np.load(path / f"links{m}.npz") as z:
        for k, x in zip(("u", "v", "a"), nodes(grid, False), strict=True):
            if k != "u":
                x = x[len(x) // 2 :]
            np.testing.assert_allclose(z[k], x, rtol=0, atol=1e-12)
        h = z["h"][..., -2:, -2:]
    raw = np.stack([0.5 * (h[..., 0, 0] - h[..., 1, 1]), h[..., 0, 1]])
    raw = np.pad(raw, ((0, 0), (0, 0), (grid[1] // 2, 0), (grid[2] // 2, 0)), mode="reflect")
    raw[1, :, : grid[1] // 2] *= -1
    return raw


def load_endpoint(file, ref, links=None, legacy=False):
    name = file.stem.removeprefix("endpoint_")
    with np.load(file, allow_pickle=False) as z:
        state = z["state"]
        if legacy:
            if state.shape != (2, 41, 47, 47) or links is not None:
                raise ValueError("Expected a dev24 main or matched endpoint")
            state = np.ascontiguousarray(np.moveaxis(state, 0, -1))
            axes = tuple(x[1:-1] for x in nodes((42, 48, 48), False))
        else:
            axes = tuple(z[k] for k in ("u", "v", "a"))
    if state.ndim != 4 or state.shape[-1] not in (2, 3, 4) or not np.isfinite(state).all():
        raise ValueError(f"Unexpected state in {name}")
    n = state.shape[-1]
    grid = tuple(x + 1 for x in state.shape[:3])
    pair = np.ascontiguousarray(state[..., -2:].transpose(3, 0, 1, 2))
    occ = np.sum(abs(state) ** 2, axis=(0, 1, 2))
    np.testing.assert_allclose(occ.sum(), 1.0, rtol=0, atol=1e-9)
    mass = occ[-2:].sum()
    for axis, wall in zip(axes, nodes(grid, False), strict=True):
        np.testing.assert_allclose(axis, wall[1:-1], rtol=0, atol=1e-12)
    fit = np.concatenate([a for _, a in slices(ref, axes)], axis=1).transpose(0, 2, 3, 1)
    sign = 1
    mismatch = None
    direct = None
    if links is not None:
        raw = load_links(links, grid)[:, 1:-1, 1:-1, 1:-1]
        sign = 1 if np.sum(raw[1] * fit[1]) >= 0 else -1
        direct = 0.5 * mass + np.sum(direction(raw) * moments(*pair))
        raw[1] *= sign
        mismatch = np.max(abs(raw - fit)) * EV
        if mismatch > 0.01:
            raise ValueError(f"Check electronic chart in {name}")
        pair[1] *= sign
    native = 0.5 * mass + np.sum(direction(fit) * moments(*pair))
    result = dict(
        case=name,
        k=n,
        source_u=grid[0],
        source_v=grid[1],
        source_a=grid[2],
        norm=occ.sum(),
        p0=occ[0] if n == 4 else 0.0,
        p1=occ[-3] if n >= 3 else 0.0,
        pair_mass=mass,
        relative_sign=sign,
        max_fit_error_eV=mismatch,
        p_upper_direct=direct,
        p_upper_native=native,
    )
    return result, spectrum(pair)


def run(folder, base, links, out, include, legacy=False):
    if legacy:
        if links is not None or include is not None:
            raise ValueError("Use --dev24 without --links or --include")
        folder = base / "outputs"
        include = ("main", "matched")
    paths = (
        [folder / f"endpoint_{x}.npz" for x in include]
        if include
        else sorted(folder.glob("endpoint_*.npz"))
    )
    if not paths:
        raise ValueError("No endpoint records")
    ref = reference(base)
    states = [load_endpoint(file, ref, links, legacy) for file in paths]
    out.mkdir(parents=True, exist_ok=True)
    fields = [*states[0][0], "model", "nu", "nv", "na", "rule", "p_lower", "p_upper"]
    filename = "dev24.csv" if legacy else "populations.csv"
    with (out / filename).open("w", encoding="utf8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        tasks = [(ref, "dev24", grid, mid) for grid in MESHES for mid in (False, True)]
        if links is not None:
            grid3 = (42, 48, 48)
            source = load_links(links, grid3)
            axes = nodes(grid3, False)
            fit = np.concatenate([a for _, a in slices(ref, axes)], axis=1).transpose(0, 2, 3, 1)
            source[1] *= 1 if np.sum(source[1] * fit[1]) >= 0 else -1
            if np.max(abs(source - fit)) * EV > 0.01:
                raise ValueError("Check electronic chart of the direct interpolant")
            tasks.append(((axes, source), "dev25", (336, 384, 128), True))
        for model, label, (nu, nv, na), mid in tasks:
            w = kernel(model, (nu, nv, na), mid)
            rule = "midpoint" if mid else "interior"
            for data, c in states:
                p = 0.5 * data["pair_mass"] + np.vdot(w, c)
                writer.writerow(
                    dict(
                        **data,
                        model=label,
                        nu=nu,
                        nv=nv,
                        na=na,
                        rule=rule,
                        p_lower=data["pair_mass"] - p,
                        p_upper=p,
                    )
                )
            print(label, nu, nv, na, rule, len(states), "cases", flush=True)
            fh.flush()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, default=HERE.parents[1] / "36_beh2_asymmetry")
    cli.add_argument("--folder", type=Path, default=HERE.parent / "outputs")
    cli.add_argument("--links", type=Path)
    cli.add_argument("--out", type=Path, default=HERE / "outputs")
    cli.add_argument("--include", nargs="+")
    cli.add_argument(
        "--dev24",
        action="store_true",
        help="Read dev24 main and matched from BASE/outputs, writing dev24.csv",
    )
    args = cli.parse_args()
    run(args.folder, args.base, args.links, args.out, args.include, args.dev24)
