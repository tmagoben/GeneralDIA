"""Generate the offline, interactive dev21 density and trajectory viewer.

Run after propagate.py. The 8-bit atlas is only for display. Scalar traces
come directly from the full wavefunctions, before cropping or quantization.
"""

import base64
import json
from io import BytesIO

import numpy as np
from PIL import Image
from propagate import HERE, OUT, plane, surface
from scipy.ndimage import map_coordinates

from generaldia.beh2_dynamics import EV, inverse

W, H, COLS = 180, 150, 21
PEAK = 1 / (2 * np.pi * 0.028 * 6.0)


def png(a):
    stream = BytesIO()
    Image.fromarray(a).save(stream, format="PNG", compress_level=6)
    return base64.b64encode(stream.getvalue()).decode("ascii")


def mesh(w, h):
    r = 1.02 + 0.72 * (np.arange(w) + 0.5) / w
    b = 40 - 80 * (np.arange(h) + 0.5) / h
    rr, bb = np.meshgrid(r, np.deg2rad(b))
    u, v = inverse(rr, bb)
    return rr, u, v


def backdrop():
    _, u, v = mesh(W * 6, H * 6)
    energy = surface().ev(u, v) * EV
    low = np.array([9, 19, 43])
    high = np.array([20, 92, 124])
    bg = low + np.sqrt(np.clip(energy / 2.4, 0, 1))[..., None] * (high - low)
    # Fixed 0.2-eV contours with a constant on-screen thickness.
    dy, dx = np.gradient(energy)
    nearest = np.maximum(1.0, np.rint(energy / 0.2)) * 0.2
    width = np.abs(energy - nearest) / np.maximum(np.hypot(dx, dy), 1e-9)
    ink = (np.clip(1.75 - width, 0, 1) * 0.52)[..., None]
    return png(np.rint(bg * (1 - ink) + np.array([74, 178, 198]) * ink).astype("uint8"))


def atlas(states, rows):
    p = plane()
    r, u, v = mesh(W, H)
    # Map from the angle and length back to the two planar coordinates.
    ix = (u - p.u[0]) / (p.u[1] - p.u[0])
    iy = (v - p.v[0]) / (p.v[1] - p.v[0])
    if ix.min() < 0 or iy.min() < 0 or ix.max() > len(p.u) - 1 or iy.max() > len(p.v) - 1:
        raise ValueError("Display requires extrapolation")
    nt = len(rows)
    if states.shape != (nt, len(p.u), len(p.v)):
        raise ValueError("Wavefunctions and time series disagree")
    tiles = np.zeros((((nt + COLS - 1) // COLS) * H, W * COLS), dtype=np.uint8)
    max_error = 0
    for index, state in enumerate(states):
        psi = map_coordinates(state, (ix, iy), order=3)
        # State coefficients already include sqrt(du dv). R/2 converts
        # du dv to dR db with b in radians. Then convert to per degree.
        density = np.abs(psi) ** 2 * (r / 2) * np.pi / 180 / p.area
        integral = density.sum() * (0.72 / W) * (80 / H)
        max_error = max(max_error, abs(integral - rows["crop_mass"][index]))
        if not np.isfinite(density).all() or density.max() > 1.001 * PEAK:
            raise ValueError("Invalid density scale")
        # Store square root for resolution in the tails, using one fixed scale.
        gray = np.rint(255 * np.sqrt(np.minimum(1, density / PEAK))).astype("uint8")
        j, i = divmod(index, COLS)
        tiles[j * H : (j + 1) * H, i * W : (i + 1) * W] = gray
    print(f"Max displayed-grid mass discrepancy before quantization: {max_error:.3e}")
    if max_error > 0.004:
        raise ValueError("Display mass discrepancy above tolerance")
    return png(tiles)


HTML = (HERE / "viewer.html.in").read_text(encoding="utf-8").rstrip()


def main():
    data = np.genfromtxt(OUT / "main.csv", delimiter=",", names=True)
    states = np.load(OUT / "main_psi.npy", mmap_mode="r", allow_pickle=False)
    np.testing.assert_allclose(data["time_fs"], np.arange(501) * 0.16, atol=1e-9, rtol=0)
    columns = [
        "time_fs",
        "R_A",
        "b_deg",
        "sigma_R_A",
        "sigma_b_deg",
        "return_probability",
        "crop_mass",
    ]
    history = np.column_stack([data[key] for key in columns]).round(9)
    html = HTML.replace(
        "__SERIES__",
        json.dumps(history.tolist(), separators=(",", ":"), allow_nan=False),
    )
    html = html.replace("__W__", str(W)).replace("__H__", str(H)).replace("__COLS__", str(COLS))
    html = html.replace("__BACKGROUND__", backdrop()).replace("__ATLAS__", atlas(states, data))
    path = OUT / "BeH2-dev21.html"
    path.write_text(html, encoding="utf-8")
    print(path, path.stat().st_size)


if __name__ == "__main__":
    main()
