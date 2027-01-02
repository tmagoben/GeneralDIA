"""Resolve the BeH2 adiabatic sign and singular kinetic metric with local FCI refinement."""

import os

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy.fft import dst
from scipy.interpolate import RectBivariateSpline
from scipy.special import jv

HERE = Path(__file__).resolve().parent
CI = 1.8210298727888907
BOHR = 0.529177210544
AUTIME = 0.024188843265864
EV = 27.21138624598
MH = 1836.152673426
MBE = 16424.2
MU, MV = 2 * MH, 2 * MH * MBE / (2 * MH + MBE)


def metric(su, sv, h):
    return (
        BOHR**2
        / (4 * h * h)
        * (
            (2 - su[:-1, 1:-1] ** 2 - su[1:, 1:-1] ** 2) / MU
            + (2 - sv[1:-1, :-1] ** 2 - sv[1:-1, 1:] ** 2) / MV
        )
    )


def source(data, stride):
    with np.load(data / f"scalar{stride}.npz") as f:
        u, v, e, su, sv = (f[k] for k in ["u", "v", "e", "su", "sv"])
    i, j = np.where(su[:, :-1] * su[:, 1:] * sv[:-1] * sv[1:] < 0)
    if len(i) != 1 or not (u[i[0]] < CI < u[i[0] + 1] and v[j[0]] < 0 < v[j[0] + 1]):
        raise ValueError("Sign outside expected plaquette")
    return u[1:-1], v[1:-1], e[1:-1, 1:-1, 1], metric(su, sv, 0.01 * stride)


def grid(data, d, radius, shifted=False):
    offset = 0.25 if shifted else 0.5
    suffix = "_shift" if shifted else ""
    if d == 2 and (shifted or radius != 0.12):
        raise ValueError("Unshifted source only at 0.01 A")
    u0, v0, e0, m0 = source(data, 1)
    if d == 2:
        return u0, v0, e0, m0, {}
    uc, vc, _, mc = source(data, 2)
    h = 0.02 / d
    nu, nv = {3: (314, 374), 4: (404, 494)}[d]
    u = CI + (np.arange(nu) - 33 * d + offset) * h
    v = (np.arange(nv) - nv // 2 + 0.5) * h
    if not (uc[0] <= u.min() < u.max() <= uc[-1] and vc[0] <= v.min() < v.max() <= vc[-1]):
        raise ValueError("Avoid extrapolating outside the physical rectangle")
    center = RectBivariateSpline(u0, v0, e0)
    mf = RectBivariateSpline(u0, v0, m0)
    coarse = RectBivariateSpline(uc, vc, mc)
    coeff = (0.01**2 - h**2) / (0.02**2 - 0.01**2)

    def outer(x, y, structured=True):
        fine = mf(x, y, grid=structured)
        return center(x, y, grid=structured), fine + coeff * (fine - coarse(x, y, grid=structured))

    e, m = outer(u, v)
    with np.load(HERE / "data" / f"patch{d}{suffix}.npz") as p:
        su, sv = p["su"], p["sv"]
        if p["h"] != h or float(p["residual"]) >= 1e-9:
            raise ValueError("Check FCI resolution")
        xp = p["energy"][1:-1, 1:-1]
        mp = metric(su, sv, h)
        r = p["samples"]
    n = len(xp) // 2
    loops = su[:, :-1] * su[:, 1:] * sv[:-1] * sv[1:]
    np.testing.assert_array_equal(np.argwhere(loops < 0), [[n, n]])
    a = CI + (r[:, 0] + offset) * h
    b = (r[:, 1] + 0.5) * h
    vh, gh = outer(a, b, False)
    exact = (
        BOHR**2
        / (4 * h * h)
        * ((2 - r[:, 3] ** 2 - r[:, 4] ** 2) / MU + (2 - r[:, 5] ** 2 - r[:, 6] ** 2) / MV)
    )
    holdout = {
        "outer_sample_count": len(a),
        "max_potential_error_eV": float(abs(r[:, 2] - vh).max() * EV),
        "max_metric_error_eV": float(abs(exact - gh).max() * EV),
        "min_core_link": float(min(abs(su).min(), abs(sv).min())),
    }
    if not 0 < radius <= 0.12:
        raise ValueError("Unknown patch")
    idx = round(radius / h)
    patch = slice(n - idx, n + idx)
    slot = np.ix_(abs(u - CI) < idx * h, abs(v) < idx * h)
    e[slot] = xp[patch, patch]
    m[slot] = mp[patch, patch]
    if m.min() <= 0 or not np.isfinite(m + e).all():
        raise ValueError("Check interpolation")
    return u, v, e, m, holdout


def initial(u, v):
    a = u[:, None]
    b = v[None, :]
    tap = np.where(a >= 1.82, 0.0, np.cos(np.pi / 2 * np.clip((a - 1.76) / 0.06, 0, 1)) ** 2)
    z = tap * np.exp(
        -0.25 * ((a - 1.6) / 0.04) ** 2 - 0.25 * ((b - 0.02) / 0.055) ** 2 + 18j * (a - 1.6) / BOHR
    )
    return z / np.linalg.norm(z)


def spectrum(m, n, h):
    return (np.pi * BOHR * np.arange(1, n + 1) / ((n + 1) * h)) ** 2 / (2 * m)


def propagator(u, v, w, h, berry, interval):
    ku = spectrum(MU, len(u), h)[:, None]
    kv = spectrum(MV, len(v), h)[None, :]
    bound_lo = w.min()
    bound_hi = ku.max() + kv.max() + w.max()
    span = 0.5 * (bound_hi - bound_lo)
    mid = 0.5 * (bound_hi + bound_lo)
    cut = np.where((u[:, None] > CI) & (v[None, :] > 0) & berry, -1.0, 1.0)

    # Every negative link can be represented on one ray. The vertical
    # kinetic term is conjugated by cut. The horizontal term stays intact.
    def sine(a, axis):
        return dst(a, axis=axis, type=1, norm="ortho", workers=1)

    def scaled(z):
        t = sine(sine(z, 0) * ku, 0)
        t += sine(sine(z * cut, 1) * kv, 1) * cut
        t += z * (w - mid)
        return t / span

    def energy(z):
        return (mid * np.vdot(z, z).real + span * np.vdot(z, scaled(z)).real) * EV

    tau = interval / AUTIME
    arg = span * tau
    nmax = int(np.ceil(arg + 17 * np.cbrt(arg) + 24))
    order = np.arange(nmax + 1)
    c = 2 * (-1j) ** order * jv(order, arg)
    c[0] *= 0.5
    if abs(c[-8:]).max() > 1e-16:
        raise ValueError("Chebyshev tail too large")

    def advance(z):
        a, b = z, scaled(z)
        total = c[0] * a + c[1] * b
        for factor in c[2:]:
            a, b = b, 2 * scaled(b) - a
            total += factor * b
        return total * np.exp(-1j * mid * tau)

    return energy, advance, nmax


def run(args):
    t0 = time.monotonic()
    d = args.divisor
    u, v, e, m, info = grid(args.data, d, args.radius, args.shifted)
    h = 0.02 / d
    berry = not args.positive
    interval = 3.0 / args.chunks
    energy, advance, nmax = propagator(u, v, e + m, h, berry, interval)
    z = initial(u, v)
    a = u[:, None]
    b = v[None, :]
    band = (a > CI + 0.12) & (a < CI + 0.48)
    strip = band & (abs(b) < 0.06)
    edge = (np.minimum(a - a.min(), a.max() - a) < 0.08 - h / 2) | (
        np.minimum(b - b.min(), b.max() - b) < 0.08 - h / 2
    )
    args.out.mkdir(parents=True, exist_ok=True)
    label = ("berry" if berry else "positive") + str(d) + "_" + str(round(100 * args.radius))
    if args.shifted:
        label += "_shift"
    print(label, info, nmax, flush=True)
    rows = []
    for i in range(args.chunks + 1):
        p = abs(z) ** 2
        row = {
            "time_fs": i * interval,
            "norm": float(p.sum()),
            "energy_eV": energy(z),
            "strip": p[strip].sum(),
            "band": p[band[:, 0]].sum(),
            "edge": p[edge].sum(),
            "core": p[(abs(a - CI) < 0.02) & (abs(b) < 0.02)].sum(),
        }
        if args.shifted:
            # Integrate partial cells to keep the detector fixed.
            def weights(lo, hi):
                return np.clip(np.minimum(u - lo, hi - u) / h + 0.5, 0, 1)

            weight = weights(CI + 0.12, CI + 0.48)
            row["strip"] = weight @ p[:, abs(v) < 0.06].sum(axis=1)
            row["band"] = weight @ p.sum(axis=1)
            row["core"] = weights(CI - 0.02, CI + 0.02) @ p[:, abs(v) < 0.02].sum(axis=1)
        rows.append(row)
        print(label, round(time.monotonic() - t0, 2), row, flush=True)
        if i < args.chunks:
            z = advance(z)
    with (args.out / f"{label}.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    info.update(order=nmax, chunks=args.chunks, grid_A=h, metric_max_eV=m.max() * EV)
    (args.out / f"{label}.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=HERE.parents[1] / "35_beh2_phase" / "data")
    cli.add_argument("--positive", action="store_true")
    cli.add_argument("--divisor", type=int, choices=[2, 3, 4], default=4)
    cli.add_argument("--chunks", type=int, choices=[1, 3, 6, 12, 24], default=3)
    cli.add_argument("--radius", type=float, choices=[0.08, 0.12], default=0.12)
    cli.add_argument("--out", type=Path, default=HERE / "outputs")
    cli.add_argument("--shifted", action="store_true")
    run(cli.parse_args())
