"""Test the fixed dev13 nine- and eleven-landmark designs on new H3+ curves."""

from __future__ import annotations

import argparse
import json
import math
import platform
import runpy
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np

import generaldia
from generaldia.electronic_structure.fci_dipoles import FCIDipoleBackend
from generaldia.h3plus_sparse import MIN_AXIS_RATIO, RANK_RTOL, select_landmarks

ROOT = Path(__file__).resolve().parents[1]
SPARSE = runpy.run_path(str(ROOT / "examples/23_h3plus_sparse.py"))
D = SPARSE["D"]
DEV10 = D["DEV10"]
IDS = (0, 1, 2, 11, 14, 72, 107, 110, 217, 157, 122)
BUDGETS = (9, 11)
BASES = ("sto-3g", "6-31g")
MESHES = (28, 56, 112)
FAMILIES = {"corrugated": 1, "figure8": 0}
CASES = ((0.859, 0.31), (0.873, -0.73), (0.891, 1.29))
LIMITS = {"worst_excess": 1e-4, "loss_mae": 1e-7, "spectrum_rad": 2e-3}
TRAIN_HASH = "0fc9956dc4ff57584a81d64ccd95f6d0504b9e1660dd073db94c44c839a7825d"
PATHS_HASH = "efbb2c37efe660ea0ea5adbf0eeb613345a27cf723261757749eaefccfa0dd71"


def fresh_paths():
    """Generate only the finest mesh. Subsample by stride, including vertex zero."""
    theta = 0.243 + 2 * math.pi * np.arange(MESHES[-1]) / MESHES[-1]
    paths = {}
    for bond, phi in CASES:
        stretch = bond + 0.004 * np.cos(2 * theta + phi)
        curves = {
            "corrugated": (0.048 + 0.008 * np.cos(3 * theta + 0.27)) * np.exp(1j * theta),
            "figure8": 0.048 + 0.020 * np.sin(theta) + 0.013j * np.sin(2 * theta),
        }
        for family, curve in curves.items():
            z = curve * np.exp(1j * phi)
            paths[f"{family}-{bond}"] = np.stack(
                [
                    DEV10["aligned_triangle"](r, q.real, q.imag)
                    for r, q in zip(stretch, z, strict=True)
                ]
            )
    return paths


def bonds(xyz):
    return np.linalg.norm(xyz[:, [0, 0, 1]] - xyz[:, [1, 2, 2]], axis=-1)


def fingerprint(xyz):
    """Keep proton order. Quantize distances to tolerate platform-specific SVD noise."""
    return sha256(np.rint(bonds(xyz) * 1e8).astype("<i8").tobytes()).hexdigest()


def winding(xyz):
    """Recover winding from the actual closed polygon, including the last edge."""
    a, b, c = bonds(xyz).T
    z = (2 * a - b - c) / np.sqrt(6) + 1j * (b - c) / np.sqrt(2)
    angles = np.angle(np.roll(z, -1) * z.conj())
    if np.min(abs(z)) < 1e-8 or np.max(abs(angles)) >= np.pi - 1e-8:
        raise ValueError("unresolved winding through the seam")
    return round(float(angles.sum() / (2 * np.pi)))


def geometry_split():
    train, earlier = D["split_geometries"]()
    old = [train, *earlier["original"].values(), *earlier["new"].values()]
    old.extend(SPARSE["fresh_paths"]().values())
    keys = DEV10["geometry_keys"]
    paths = fresh_paths()
    new = np.concatenate(list(paths.values()))
    if len(keys(new)) != len(new) or keys(new) & keys(np.concatenate(old)):
        raise ValueError("duplicate or leaked test shape")
    for name, xyz in paths.items():
        turns = FAMILIES[name.split("-")[0]]
        for n in MESHES:
            if winding(xyz[:: MESHES[-1] // n]) != turns:
                raise ValueError("unexpected path winding")
    if fingerprint(train) != TRAIN_HASH or fingerprint(new) != PATHS_HASH:
        raise ValueError("frozen geometry or input ordering changed")
    if any(select_landmarks(train, [0, 1, 2], m) != list(IDS[:m]) for m in BUDGETS):
        raise ValueError("dev13 landmark sequence changed")
    if SPARSE["LIMITS"] != LIMITS or RANK_RTOL != 1e-10 or MIN_AXIS_RATIO != 0.15:
        raise ValueError("dev13 retention limits or fit parameters changed")
    return train, paths


def group_summary(paths, labels=None):
    """Reapply dev13 thresholds and expose diagnostics that pooling can obscure."""
    if labels is None:
        labels = ["dense", *(f"selected{m}" for m in BUDGETS)]
    result = SPARSE["summary"](paths, labels)
    for k, models in result.items():
        records = [p["records"][k] for p in paths.values()]
        physical = np.asarray([r["physical_projection_loss"] for r in records])
        mean_loss = float(physical.mean())
        if not np.isfinite(physical).all() or physical.min() < -1e-10 or mean_loss <= 0:
            raise ValueError("invalid physical projection loss")
        valid = all(p["physical_topology"]["pass"] for p in paths.values())
        dense = np.array([r["models"]["dense"]["errors"] for r in records])
        for label, row in models.items():
            errors = np.array([r["models"][label]["errors"] for r in records])
            row["max_paired_excess"] = float((errors - dense).max())
            row["mean_physical_loss"] = mean_loss
            row["normalized_loss_mae"] = row["loss_mae"] / mean_loss
            if label != "dense":
                row["retained"] = row["retained"] and valid and models["dense"]["passed"]
    return result


def summarize(paths):
    groups = {"pooled": group_summary(paths)}
    for family in FAMILIES:
        subset = {name: row for name, row in paths.items() if name.startswith(f"{family}-")}
        groups[family] = group_summary(subset)
    return groups


def decision(primary):
    """List all failed primary comparisons. Never select a finer mesh post hoc."""
    failed = {}
    for m in BUDGETS:
        label = f"selected{m}"
        failed[label] = [
            f"{group}/{k}"
            for group, settings in primary.items()
            for k, rows in settings.items()
            if not rows[label]["retained"]
        ]
    return failed


def benchmark(basis, check_fci=False):
    train, paths = geometry_split()
    operators, models, designs, times, _ = SPARSE["fit_models"](
        train, basis, compare=True, draws=0, landmarks=11, prefixes=(9,)
    )
    if check_fci:
        backend = FCIDipoleBackend(
            basis=basis, n_states=4, charge=1, conv_tol=1e-11, max_orbitals=8
        )
    meshes = {}
    for n in MESHES:
        records = {}
        for name, finest in paths.items():
            xyz = finest[:: MESHES[-1] // n]
            phase = abs(winding(xyz)) * math.pi
            predicted = SPARSE["predict"](operators, models, xyz)
            ref = D["physical_reference"](xyz, basis)
            row = SPARSE["assess"](predicted, ref, phase)
            row["physical_topology"] = D["topology"](ref[0], ref[2], phase)
            if check_fci:
                independent = DEV10["physical_loop"](backend, xyz, name)[-1]
                delta = D["max_difference"](independent.numpy(), ref[-1].numpy())
                if delta > D["GATES"]["reference_atol_e_bohr"]:
                    raise ValueError("independent determinant FCI disagreement")
                row["fci_max_abs_e_bohr"] = delta
            records[name] = row
        meshes[str(n)] = {
            "paths": records,
            "groups": summarize(records),
            "physical_pass": all(row["passed"] for row in records.values()),
        }
    return {
        "basis": basis,
        "training_frames": len(train),
        "designs": designs,
        "seconds": times,
        "meshes": meshes,
        "primary_failures": decision(meshes[str(MESHES[0])]["groups"]),
        "physical_pass": all(mesh["physical_pass"] for mesh in meshes.values()),
    }


def compact(results):
    """Keep primary scores and normalized loss on each finer mesh."""
    out = {}
    for r in results:
        primary = r["meshes"][str(MESHES[0])]["groups"]
        out[r["basis"]] = {
            "primary_failures": r["primary_failures"],
            "primary": primary,
            "refinement": {
                n: {
                    family: {
                        k: {label: row["normalized_loss_mae"] for label, row in models.items()}
                        for k, models in settings.items()
                    }
                    for family, settings in mesh["groups"].items()
                }
                for n, mesh in r["meshes"].items()
                if int(n) != MESHES[0]
            },
        }
    return out


def source_hashes():
    """Fingerprint the examples and the package actually imported, including wheel installs."""
    package = Path(generaldia.__file__).resolve().parent
    sources = [
        Path(__file__).resolve(),
        *ROOT.glob("examples/2[0123]_*.py"),
        *package.glob("h3plus*.py"),
        package / "topology.py",
        *package.glob("electronic_structure/*.py"),
    ]
    return {
        f.relative_to(ROOT if f.parent.name == "examples" else package.parent).as_posix(): sha256(
            f.read_bytes()
        ).hexdigest()
        for f in sources
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-fci", action="store_true", help="check every mesh and direction")
    parser.add_argument("--summary", action="store_true", help="emit the regression fixture")
    args = parser.parse_args()
    train, paths = geometry_split()
    results = [benchmark(b, args.check_fci) for b in BASES]
    report = {
        "schema": "generaldia.h3plus-frozen.v1",
        "primary_edges": MESHES[0],
        "mesh_edges": MESHES,
        "test_path_order": list(paths),
        "finest_paths_angstrom": {name: xyz.tolist() for name, xyz in paths.items()},
        "ordered_train_bonds_sha256": fingerprint(train),
        "ordered_test_bonds_sha256": fingerprint(np.concatenate(list(paths.values()))),
        "anchors_angstrom": SPARSE["ANCHORS"],
        "physical_gates": D["GATES"],
        "retention_limits": LIMITS,
        "rank_rtol": RANK_RTOL,
        "axis_floor": MIN_AXIS_RATIO,
        "fci_checked": args.check_fci,
        "python": platform.python_version(),
        "versions": {k: version(k) for k in ("numpy", "torch", "pyscf", "generaldia")},
        "source_sha256": source_hashes(),
        "results": results,
        "physical_pass": all(r["physical_pass"] for r in results),
        "primary_retained": {
            label: all(not r["primary_failures"][label] for r in results)
            for label in (f"selected{m}" for m in BUDGETS)
        },
    }
    output = compact(results) if args.summary and report["physical_pass"] else report
    print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))
    raise SystemExit(0 if report["physical_pass"] else 1)


if __name__ == "__main__":
    main()
