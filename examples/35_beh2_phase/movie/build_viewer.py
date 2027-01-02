"""Bundle the supplied 0 to 5 fs dev23 reference run into an offline HTML viewer.

Usage: python build_viewer.py --data ../results
Requires Pillow with WebP support, NumPy, FFmpeg and the dev23 reference MP4.
The map raster is cropped from the renderer's verified 1080p frame layout.
"""

import argparse
import base64
import io
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent


def encode(raw):
    return base64.b64encode(raw).decode("ascii")


def extract(video, count):
    frames = []
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-threads",
        "2",
        "-i",
        str(video),
        "-vf",
        "crop=800:700:124:216",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "-threads",
        "1",
        "pipe:1",
    ]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
        for _ in range(count):
            raw = proc.stdout.read(800 * 700 * 3)
            pic = Image.frombytes("RGB", (800, 700), raw)
            packet = io.BytesIO()
            pic.save(packet, "WEBP", quality=88, method=2)
            frames.append(encode(packet.getvalue()))
        if proc.stdout.read(1) or proc.wait():
            raise ValueError("Check the reference movie frame count")
    return frames


def read_data(folder):
    single = np.genfromtxt(folder / "flow.csv", delimiter=",", names=True)
    pair = np.genfromtxt(folder / "interference1.csv", delimiter=",", names=True)
    data = {}
    for rows in [single, pair]:
        np.testing.assert_allclose(rows["time_fs"], np.arange(201) * 0.025, atol=1e-9)
        for key in rows.dtype.names:
            data[key] = rows[key].tolist()
    S = pair["initial_overlap"][0]
    np.testing.assert_allclose(S, 0.03917684398136182, atol=1e-8, rtol=0)
    for key in (
        "p2",
        "lower_center",
        "upper_center",
        "lower_axis_Ainv",
        "upper_axis_Ainv",
    ):
        average = ((1 + S) * pair["inphase_" + key] + (1 - S) * pair["antiphase_" + key]) / 2
        np.testing.assert_allclose(average, pair["mixture_" + key], atol=1e-10, rtol=0)
    np.testing.assert_allclose(single["p2"].max(), 0.441474379, atol=1e-7, rtol=0)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE)
    parser.add_argument("--video", type=Path, default=HERE / "BeH2-dev23.mp4")
    parser.add_argument("--output", type=Path, default=HERE / "BeH2-dev23.html")
    args = parser.parse_args()
    data = read_data(args.data)
    page = (HERE / "viewer.html.in").read_text(encoding="utf8")
    frames = extract(args.video, len(data["time_fs"]))
    page = page.replace("@@SERIES@@", json.dumps(data, allow_nan=False, separators=(",", ":")))
    page = page.replace("@@FRAMES@@", json.dumps(frames, separators=(",", ":")))
    for name, kind in [
        ("dm-mono/DMMono_400Regular", "MONO"),
        ("inter/Inter_400Regular", "BODY"),
        ("dm-sans/DMSans_700Bold", "TITLE"),
    ]:
        f = HERE / "fonts" / f"{name}.ttf"
        page = page.replace(f"@@{kind}@@", encode(f.read_bytes())).replace(
            f"@@OFL{kind}@@", (f.parent / "OFL.txt").read_text(encoding="utf8")
        )
    args.output.write_text(page, encoding="utf8")
    print(args.output, args.output.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
