"""Match the energy of each coherent BeH2 mirror pair before propagation."""

import os

if __name__ == "__main__":
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"

import argparse
import csv
import importlib.util
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "34_beh2_multistate"
if (HERE.parent / "run.py").is_file() and (HERE.parent / "data/grid1.npz").is_file():
    BASE = HERE.parent
TARGET = 11.640771608847684
PERIOD = 0.025
CI = 1.8210298727888907
ANGLES = (0, 30, 60, 90, 120, 150, 180, -90, None)

CASES = [
    *[(1, angle, 1) for angle in ANGLES],
    *[(2, angle, 1) for angle in ANGLES],
    *[(2, angle, 2) for angle in (0, 180)],
]


def module(base):
    sys.path.insert(0, str(base))
    try:
        spec = importlib.util.spec_from_file_location("dev22_run", base / "run.py")
        model = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(model)
    finally:
        sys.path.pop(0)
    return model


def moments(box, z, ev):
    """Apply the full Hamiltonian for an independent mean and the energy spread."""
    from scipy.fft import dst

    hz = np.einsum("...ij,...j->...i", box.h, z)
    for axis, (q, t) in enumerate(((box.qu, box.tu), (box.qv, box.tv))):
        y = np.einsum("...ij,...j->...i", q, z)
        spec = dst(y, type=1, axis=axis, norm="ortho", workers=1)
        kinetic = dst(t * spec, type=1, axis=axis, norm="ortho", workers=1)
        hz += np.einsum("...ji,...j->...i", q, kinetic)
    energy = np.vdot(z, hz)
    if abs(energy.imag) > 1e-12:
        raise ValueError("Complex energy expectation")
    return ev * energy.real, ev * np.linalg.norm(hz - energy.real * z)


def prepare(model, box, su, sv, angle, parity):
    """Use exact discrete energies on this mesh, with the metric term included."""

    from scipy.optimize import brentq

    def launch(p):
        x = model.initial(box, su, sv, offset=0.14, momentum=p)
        y = model.initial(box, su, sv, offset=-0.14, momentum=p)
        s = np.vdot(x, y)
        if abs(s.imag) > 1e-12 or abs(s.real) >= 1:
            raise ValueError("Invalid overlap")
        if angle is None:
            return x, x, y, s.real
        phi = np.deg2rad(angle)
        z = (x + np.exp(1j * phi) * y) / np.sqrt(2 * (1 + s.real * np.cos(phi)))
        return z, x, y, s.real

    def energy(p):
        z, x, y, _ = launch(p)
        if angle is None:
            return model.EV * (box.energy(x) + box.energy(y)) / 2
        return model.EV * box.energy(z)

    fixed = energy(18.0)
    pu = brentq(lambda p: energy(p) - TARGET, 16.0, 20.0, xtol=1e-13)
    z, x, y, s = launch(pu)
    image = -x[:, ::-1].copy()
    image[:, len(box.v) // 2] *= parity
    np.testing.assert_allclose(image, y, atol=1e-12, rtol=0)
    ex, ey = box.energy(x) * model.EV, box.energy(y) * model.EV
    np.testing.assert_allclose(ex, ey, atol=1e-11, rtol=0)
    eplus = box.energy((x + y) / np.sqrt(2 * (1 + s))) * model.EV
    eminus = box.energy((x - y) / np.sqrt(2 * (1 - s))) * model.EV
    c = 0.0 if angle is None else np.cos(np.deg2rad(angle))
    w = (1 + s) * (1 + c) / (2 * (1 + s * c))
    predicted = w * eplus + (1 - w) * eminus
    np.testing.assert_allclose([predicted, box.energy(z) * model.EV], TARGET, atol=1e-10, rtol=0)
    mix = (abs(x) ** 2 + abs(y) ** 2) * 0.5
    density_distance = 0.0 if angle is None else abs(abs(z) ** 2 - mix).sum() * 0.5
    direct, sigma = moments(box, z, model.EV)
    np.testing.assert_allclose(direct, TARGET, atol=1e-10, rtol=0)
    info = dict(
        energy_direct_eV=direct,
        sigma_eV=sigma,
        momentum_au=pu,
        overlap=s,
        energy_fixed18_eV=fixed,
        energy_plus_eV=eplus,
        energy_minus_eV=eminus,
        weight_plus=w,
        energy_projected_eV=predicted,
        launch_tv_vs_mix=density_distance,
    )
    return z, info


def key(item):
    stride, angle, steps = item
    label = "mix" if angle is None else f"phi{angle}"
    return f"grid{stride}_{label}" + ("_half" if steps == 2 else "")


def realize(args):
    base, item, out = args
    start = time.monotonic()
    model = module(base)
    stride, angle, steps = item
    name = key(item)
    box, su, sv = model.load(stride=stride)
    with np.load(base / "data" / f"grid{stride}.npz") as f:
        parity = f["parity"][1:-1]
    z, meta = prepare(model, box, su, sv, angle, parity)
    dt = PERIOD / steps
    step = box.stepper(dt)
    u, v = box.u[:, None], box.v[None, :]
    h = box.u[1] - box.u[0]
    edge = (np.minimum(u - u.min(), u.max() - u) < 0.08 - h / 2) | (
        np.minimum(v - v.min(), v.max() - v) < 0.08 - h / 2
    )
    mid = len(box.v) // 2
    down = box.u > CI
    record = []
    for n in range(201):
        q = abs(z) ** 2
        # Reflection of the positive-offset arm provides the other half
        # of the incoherent mixture. Its energy is identical by symmetry.
        if angle is None:
            q = (q + q[:, ::-1]) * 0.5
        totals = q.sum(axis=(0, 1))
        prob = q.sum(axis=2)
        record.append(
            dict(
                time_fs=n * PERIOD,
                p0=totals[0],
                p1=totals[1],
                p2=totals[2],
                norm=totals.sum(),
                energy_eV=box.energy(z) * model.EV,
                edge_mass=prob[edge].sum(),
                mean_v_A=np.sum(prob * v),
                side_difference=prob[:, mid + 1 :].sum() - prob[:, :mid].sum(),
                p2_side_difference=q[:, mid + 1 :, 2].sum() - q[:, :mid, 2].sum(),
                lower_axis_Ainv=q[down, mid, 1].sum() / h,
                upper_axis_Ainv=q[down, mid, 2].sum() / h,
            )
        )
        if n < 200:
            for _ in range(steps):
                z = step(z)
    if stride == 1 and angle in (90, -90):
        np.savez_compressed(
            out / f"{name}.npz",
            u=box.u,
            v=box.v,
            upper_density=(q[..., 2] / h**2).astype(np.float32),
        )
    write(out / f"{name}.csv", record)
    print(
        name,
        meta["momentum_au"],
        record[-1]["p2"],
        record[-1]["mean_v_A"],
        record[-1]["edge_mass"],
        round(time.monotonic() - start, 1),
        flush=True,
    )
    return dict(case=name, mesh_A=0.01 * stride, dt_fs=dt, phase_deg=angle, **meta)


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, default=BASE)
    cli.add_argument("--out", type=Path, default=HERE / "outputs")
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    tasks = [(args.base.resolve(), case, args.out.resolve()) for case in CASES]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(realize, tasks))
    write(args.out / "launches.csv", rows)


if __name__ == "__main__":
    main()
