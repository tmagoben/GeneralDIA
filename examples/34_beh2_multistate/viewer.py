"""Build the self-contained 0 to 5 fs BeH2 viewer from full-grid channel probabilities.

Run python viewer.py path/to/main.npz. Optionally supply --csv path/to/main.csv.
The density atlas is quantized for display only. Populations and mean distances
are computed first from the full simulation grid without renormalizing channels.
"""

import argparse
import base64
import json
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

HERE = Path(__file__).resolve().parent
WIDTH, HEIGHT, COLS, NT = 216, 162, 15, 201
LO, HI, ANGLE = 1.30, 2.90, 50.0
CI = 1.8210298727888947
MINIMUM = 1e-4


def png(tile):
    output = BytesIO()
    Image.fromarray(tile).save(output, format="PNG")
    return base64.b64encode(output.getvalue()).decode("ascii")


def coverage(u, v, n=10):
    """Estimate fraction inside display limits for each grid cell."""
    dx = (np.arange(n) + 0.5) / n - 0.5
    fraction = np.zeros((len(u), len(v)))
    for a in dx:
        x = u[:, None] + a * (u[1] - u[0])
        for b in dx:
            y = v[None, :] + b * (v[1] - v[0])
            rr = x * x + y * y
            fraction += (
                (rr >= LO**2) & (rr <= HI**2) & (abs(y) <= x * np.tan(np.deg2rad(ANGLE) / 2))
            )
    return fraction / (n * n)


def frames(npz, csv=None):
    with np.load(npz, allow_pickle=False) as data:
        t, u, v, rho = (data[k] for k in ("time", "u", "v", "density"))
    if rho.shape != (len(t), 3, len(u), len(v)) or rho.dtype.kind != "f":
        raise ValueError("Expected (time, 3, u, v) real cell probabilities")
    t, rho = t[:NT], rho[:NT]
    np.testing.assert_allclose(t, 0.025 * np.arange(NT), rtol=0, atol=1e-9)
    for x in (u, v):
        if x.ndim != 1 or len(x) < 2 or x[0] >= x[1] or not np.allclose(np.diff(x), x[1] - x[0]):
            raise ValueError("Uniform increasing axes required")
    if not np.isfinite(rho).all() or rho.min() < 0:
        raise ValueError("Expected finite nonnegative densities")
    pop = rho.sum(axis=(2, 3), dtype=float)
    np.testing.assert_allclose(pop.sum(axis=1), 1, rtol=0, atol=1e-6)
    radius = np.hypot(u[:, None], v[None, :])
    area = (u[1] - u[0]) * (v[1] - v[0])
    moment = np.einsum("tcij,ij->tc", rho, radius)
    total = moment.sum(axis=1) / pop.sum(axis=1)
    conditional = np.divide(moment, pop, where=pop >= 1e-6, out=np.zeros_like(pop))
    if csv:
        obs = np.genfromtxt(csv, delimiter=",", names=True)[:NT]
        np.testing.assert_allclose(obs["time_fs"], t, rtol=0, atol=1e-9)
        for j in range(3):
            np.testing.assert_allclose(obs[f"p{j}"], pop[:, j], rtol=0, atol=1e-9)
            if j:
                mask = pop[:, j] >= 1e-6
                np.testing.assert_allclose(
                    obs[f"R{j}_A"][mask], conditional[mask, j], rtol=0, atol=1e-9
                )
    # The coordinate transformation uses b in radians. Convert to density per degree.
    r, b = np.meshgrid(
        LO + (HI - LO) * (np.arange(WIDTH) + 0.5) / WIDTH,
        ANGLE * (1 - 2 * (np.arange(HEIGHT) + 0.5) / HEIGHT),
    )
    x, y = r * np.cos(np.deg2rad(b) / 2), r * np.sin(np.deg2rad(b) / 2)
    coords = np.stack([(x - u[0]) / (u[1] - u[0]), (y - v[0]) / (v[1] - v[0])])
    if x.min() < u[0] or x.max() > u[-1] or y.min() < v[0] or y.max() > v[-1]:
        raise ValueError("Density map requires extrapolation")
    jac = r * np.pi / (360 * area)
    mass = np.einsum("tcij,ij->tc", rho, coverage(u, v))
    peak = np.max(rho.sum(axis=1) * radius * np.pi / (360 * area))
    step = 10.0 ** (np.floor(np.log10(peak)) - 1)
    top = float(np.ceil(peak / step) * step)
    tiles = np.zeros((3, ((NT + COLS - 1) // COLS) * HEIGHT, COLS * WIDTH), dtype=np.uint8)
    err = 0.0
    for i, q in enumerate(rho):
        raw = (
            np.stack(
                [map_coordinates(z, coords, order=1, mode="grid-constant", cval=0.0) for z in q]
            )
            * jac
        )
        delta = raw.mean(axis=(1, 2)) * (HI - LO) * 2 * ANGLE - mass[i]
        err = max(err, abs(delta).max(), abs(delta.sum()))
        layers = np.stack([raw.sum(axis=0), raw[1], raw[2]])
        if layers.max() > top:
            raise ValueError("Density exceeds color limit")
        level = np.log(np.maximum(layers, MINIMUM) / MINIMUM) / np.log(top / MINIMUM)
        j, k = divmod(i, COLS)
        tiles[:, j * HEIGHT : (j + 1) * HEIGHT, k * WIDTH : (k + 1) * WIDTH] = np.rint(
            level * 255
        ).astype(np.uint8)
    print(f"Maximum pre-quantization probability discrepancy {err:.3g}")
    if err > 1e-3:
        raise ValueError("Density conversion failed its viewport mass check")
    rows = np.column_stack([t, pop, total, conditional[:, 1:], mass.sum(axis=1)]).round(12)
    return dict(
        rows=rows.tolist(),
        width=WIDTH,
        height=HEIGHT,
        cols=COLS,
        lo=LO,
        hi=HI,
        angle=ANGLE,
        ci=CI,
        peak=int(np.argmax(pop[:, 2])),
        top=top,
        atlas=[png(tile) for tile in tiles],
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("npz", type=Path)
    cli.add_argument("--csv", type=Path)
    cli.add_argument("--output", type=Path, default=HERE / "BeH2-dev22.html")
    args = cli.parse_args()
    data = frames(args.npz, args.csv)
    template = (HERE / "viewer.html.in").read_text(encoding="utf-8")
    args.output.write_text(
        template.replace("__DATA__", json.dumps(data, allow_nan=False, separators=(",", ":"))),
        encoding="utf-8",
    )
    print(
        args.output, args.output.stat().st_size, "bytes", data["peak"], data["rows"][data["peak"]]
    )


if __name__ == "__main__":
    main()
