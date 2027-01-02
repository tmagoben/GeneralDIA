"""Launch a physical-link BeH2 packet and matched controls on the dev24 box."""

import os

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
import argparse
import csv
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.optimize import brentq

from generaldia.beh2_dynamics import BOHR, EV
from generaldia.coupled_plane import mv, trans
from generaldia.coupled_volume import CoupledVolume

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE / "outputs"
DT = 0.0125
CASES = (
    "main",
    "pair",
    "three",
    "no_metric",
    "pair_transport",
    "frozen",
    "matched",
    "equal_energy",
    "coarse",
    "coarse_pair",
    "coarse_gauge",
    "coarse_half",
    "coarse_mirror",
    "coarse_matched",
    "coarse_frozen",
    "coarse_pair_transport",
    "coarse_no_metric",
    "coarse_three",
    "half",
)
X = np.array([1, -1, -1, 1])
Z = np.array([1, -1, 1, 1])


def extend(field, axis, direction, parities):
    """A reflected forward bond in its own direction must also reverse ends."""
    b = field.swapaxes(0, axis)
    reflected = trans(b[::-1]) if axis == direction else b[:0:-1]
    signs = np.outer(parities, parities)
    return np.concatenate((signs * reflected, b), axis=0).swapaxes(0, axis).copy()


def fields(m, folder=DATA):
    with np.load(Path(folder) / f"links{m}.npz") as f:
        u, v, a = (f[name] for name in ("u", "v", "a"))
        if (
            np.max(abs(f["xp"] - X)) > 1e-7
            or np.max(abs(f["zp"] - Z)) > 1e-7
            or f["res"].max() > 1e-8
            or f["gap"].min() <= 0
            or f["sigma"].min() < 0.1
        ):
            raise ValueError("Review symmetry, projection, residuals and gap")
        values = []
        for direction, key in enumerate(("su", "sv", "sa", "h")):
            z = extend(f[key], 1, direction, X)
            values.append(extend(z, 2, direction, Z))
    return u, np.r_[-v[:0:-1], v], np.r_[-a[:0:-1], a], values[-1], *values[:3]


def local_rotation(h, links):
    """Apply a deterministic but independent orthogonal matrix at every geometry."""
    q = np.linalg.qr(np.random.default_rng(2501).normal(size=h.shape))[0]
    q[1::2, ::2, ::2, :, 0] *= -1
    out = []
    for axis, s in enumerate(links):
        o = q.swapaxes(0, axis)
        out.append((trans(o[:-1]) @ s.swapaxes(0, axis) @ o[1:]).swapaxes(0, axis))
    return trans(q) @ h @ q, out, q[1:-1, 1:-1, 1:-1]


def prepare(case, folder=DATA):
    m = 2 if case.startswith("coarse") else 3
    u, v, a, h, *links = fields(m, folder)
    label = case.removeprefix("coarse_")
    n = 2 if label in ("pair", "pair_transport", "frozen") else 3 if label == "three" else 4
    h = h[..., -n:, -n:].copy()
    links = [s[..., -n:, -n:].copy() for s in links]
    if label == "frozen":
        links = [np.broadcast_to(np.eye(n), s.shape) for s in links]
    # Measure in the bare electronic basis, excluding the kinetic metric.
    pair = h[1:-1, 1:-1, 1:-1, -2:, -2:]
    diff = 0.5 * (pair[..., 1, 1] - pair[..., 0, 0])
    if np.min(np.hypot(diff, pair[..., 0, 1])) < 1.0e-11:
        raise ValueError("Degenerate measurement node")
    theta = 0.5 * np.arctan2(pair[..., 0, 1], diff)
    o = None
    if case == "coarse_gauge":
        h, links, o = local_rotation(h, links)
    model = CoupledVolume(
        u, v, a, h, *links, metric=label not in ("no_metric", "pair_transport", "frozen")
    )
    return model, o, np.cos(theta), np.sin(theta)


def launch(p, o, offset, momentum):
    x, y, z = p.u[:, None, None], p.v[None, :, None], p.a[None, None, :]
    b = np.zeros(p.shape, complex)
    b[..., -2] = np.exp(
        -0.25
        * (((x - 1.675) / 0.043) ** 2 + ((y - 0.02) / 0.048) ** 2 + ((z - offset) / 0.045) ** 2)
        + 1j * momentum * (x - 1.675) / BOHR
    )
    b /= np.linalg.norm(b)
    return b if o is None else mv(trans(o), b)


def initial(p, o, case):
    offset = 0.08
    momentum = 24.0
    if case == "coarse_mirror":
        offset = -offset
    if case in ("matched", "coarse_matched", "equal_energy"):
        target = p.energy(launch(p, o, offset, momentum))
        if case == "equal_energy":
            target = 13.149090471286021 / EV
        else:
            offset = 0.0

        def delta(q):
            return p.energy(launch(p, o, offset, q)) - target

        momentum = brentq(delta, 21, 27, xtol=1e-12)
    return launch(p, o, offset, momentum), momentum


def observe(z, c, s):
    w = abs(z) ** 2
    w[..., -2] = abs(c * z[..., -2] - s * z[..., -1]) ** 2
    w[..., -1] = abs(s * z[..., -2] + c * z[..., -1]) ** 2
    return w


def run(case="main", out=OUT, folder=DATA):
    start = monotonic()
    out.mkdir(exist_ok=True, parents=True)
    p, o, c, s = prepare(case, folder)
    b, momentum = initial(p, o, case)
    nsteps = 2 if case in ("coarse_half", "half") else 1
    step = p.stepper(DT / nsteps)
    u, v, a = p.u, p.v, p.a
    x, y, z = u[:, None, None], v[None, :, None], a[None, None, :]
    edge = (
        (np.minimum(x - 1.38, 2.22 - x) < 0.0600001) | (abs(y) > 0.4199999) | (abs(z) > 0.4199999)
    )
    plus, minus = np.hypot(x + z, y), np.hypot(x - z, y)
    history = np.empty((101, 4, len(u), len(v), len(a)), np.float32) if case == "main" else None
    rows = []
    for i in range(101):
        ref = b if o is None else mv(o, b)
        w = observe(ref, c, s)
        mass = w.sum(axis=-1)
        pop = np.zeros(4)
        pop[-p.shape[-1] :] = w.sum(axis=(0, 1, 2))
        if history is not None:
            history[i] = np.moveaxis(w, -1, 0)
        rows.append(
            dict(
                time_fs=i * DT,
                momentum_au=momentum,
                norm=mass.sum(),
                energy_eV=p.energy(b) * EV,
                edge=mass[edge].sum(),
                p0=pop[0],
                p1=pop[1],
                p2=pop[2],
                p3=pop[3],
                mean_u_A=np.sum(mass * x),
                mean_v_A=np.sum(mass * y),
                mean_a_A=np.sum(mass * z),
                mean_difference_A=np.sum(mass * (plus - minus)),
                metric_eV=np.vdot(b, mv(p.g, b)).real * EV,
            )
        )
        if i % 20 == 0:
            print(case, i, round(monotonic() - start, 2), rows[-1], flush=True)
        if i < 100:
            for _ in range(nsteps):
                b = step(b)
    np.savez(out / f"endpoint_{case}.npz", state=ref, u=u, v=v, a=a)
    if history is not None:
        np.savez(out / "packet.npz", u=u, v=v, a=a, time=np.arange(101) * DT, weights=history)
    with (out / f"{case}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--case", choices=(*CASES, "all"), default="main")
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--data", type=Path, default=DATA)
    args = cli.parse_args()
    for name in CASES if args.case == "all" else [args.case]:
        run(name, args.out, args.data)
