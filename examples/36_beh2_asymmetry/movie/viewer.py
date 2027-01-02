"""Extract frame-specific isosurfaces and a self-contained 3D viewer."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
from animate import BOUNDS, HERE, Record
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
from vtkmodules.vtkCommonDataModel import vtkImageData
from vtkmodules.vtkFiltersCore import vtkFlyingEdges3D


def encoded(data):
    return base64.b64encode(data).decode("ascii")


def meshes(rec):
    grid = vtkImageData()
    grid.SetDimensions(*map(len, rec.axes))
    grid.SetSpacing(*rec.h)
    grid.SetOrigin(*rec.first)
    contour = vtkFlyingEdges3D()
    contour.SetInputData(grid)
    contour.ComputeNormalsOn()
    contour.ComputeScalarsOff()
    count = 0
    chunks = []
    errors = []
    for w in rec.weights:
        ranked = np.sort(w.ravel())[::-1]
        cumul = np.cumsum(ranked, dtype=float)
        targets = np.array([0.50, 0.90])
        indices = np.searchsorted(cumul, targets)
        errors.extend(cumul[indices] - targets)
        grid.GetPointData().SetScalars(numpy_to_vtk(w.ravel(order="F"), deep=True))
        for value in ranked[indices]:
            contour.SetValue(0, float(value))
            contour.Update()
            surf = contour.GetOutput()
            coords = vtk_to_numpy(surf.GetPoints().GetData())
            normals = vtk_to_numpy(surf.GetPointData().GetNormals())
            indices = vtk_to_numpy(surf.GetPolys().GetConnectivityArray())
            if not (
                3 * surf.GetNumberOfPolys() == len(indices) and indices.max() < len(coords) < 65535
            ):
                raise ValueError("Invalid triangulation")
            if not (np.all(coords >= BOUNDS[:, 0]) and np.all(coords <= BOUNDS[:, 1])):
                raise ValueError("Surface outside display bounds")
            if not np.all(np.isfinite(normals)):
                raise ValueError("Invalid normals")
            xyz = (coords - BOUNDS.mean(1)) / np.ptp(BOUNDS, axis=1)
            q = np.concatenate((xyz, normals), axis=1)
            packed = np.rint(q * 32760).astype("<i2")
            header = np.array([len(q), len(indices)], dtype="<u4").tobytes()
            chunks.append(encoded(header + packed.tobytes() + indices.astype("<u2").tobytes()))
            count += len(indices) // 3
    print("Triangles", count, "maximum probability excess", max(errors))
    return chunks


def build(source, csv, destination):
    rec = Record(source)
    d = np.genfromtxt(csv, delimiter=",", names=True)
    for key, series in zip(
        ("time_fs", "u_A", "v_A", "a_A", "plus_A", "minus_A", "difference_A"),
        (rec.time, *rec.xyz.T, *rec.bonds.T, rec.difference),
        strict=True,
    ):
        np.testing.assert_allclose(series, d[key], atol=1.0e-7, rtol=0)
    page = (HERE / "viewer.html.in").read_text(encoding="utf8")
    data = {k: d[k].tolist() for k in d.dtype.names}
    page = page.replace("@@DATA@@", json.dumps(data, allow_nan=False))
    page = page.replace("@@MESH@@", json.dumps(meshes(rec)))
    page = page.replace("@@BOUNDS@@", json.dumps(BOUNDS.tolist()))
    for kind, file in [
        ("BOLD", "inter/Inter_700Bold"),
        ("BODY", "inter/Inter_400Regular"),
        ("MONO", "dm-mono/DMMono_400Regular"),
    ]:
        f = HERE / "fonts" / (file + ".ttf")
        page = page.replace("@@" + kind + "@@", encoded(f.read_bytes()))
        page = page.replace(
            "@@OFL" + kind + "@@", (f.parent / "OFL.txt").read_text(encoding="utf8")
        )
    destination.write_text(page, encoding="utf8")
    print(destination, destination.stat().st_size)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=HERE.parent / "outputs" / "packet.npz")
    cli.add_argument("--csv", type=Path, default=HERE.parent / "outputs" / "main.csv")
    cli.add_argument("--out", type=Path, default=HERE / "BeH2-dev24.html")
    args = cli.parse_args()
    build(args.input, args.csv, args.out)
