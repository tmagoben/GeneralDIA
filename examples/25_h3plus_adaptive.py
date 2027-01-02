"""Choose H3+ landmarks sequentially, then compare transport on matched paths."""

from __future__ import annotations

import argparse
import json
import math
import platform
import runpy
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np

from generaldia import acquire_landmarks, fit_sparse_transport, fit_transport, select_landmarks
from generaldia.electronic_structure.fci_dipoles import FCIDipoleBackend
from generaldia.electronic_structure.h3plus_frames import singlet_frame
from generaldia.electronic_structure.h3plus_gram import SingletColumnReader, singlet_gram
from generaldia.h3plus_adaptive import DEFAULT_TOLERANCE, TIE_ATOL, _projection
from generaldia.h3plus_sparse import MIN_AXIS_RATIO, RANK_RTOL

HERE = Path(__file__).resolve().parent
PATHS = runpy.run_path(str(HERE / "h3plus_matched_paths.py"))
FROZEN = PATHS["FROZEN"]
SPARSE = FROZEN["SPARSE"]
D = FROZEN["D"]
CAP = 16
MESHES = (28, 14)


def acquire(train, basis):
    """No validation geometry, dense matrix, or alternative design enters selection."""
    frames = [singlet_frame(x, basis) for x in train]
    reader = SingletColumnReader(frames)
    design = acquire_landmarks(train, reader, max_landmarks=CAP)
    if reader.indices != design.indices or reader.pairs != design.trace[-1].pairs:
        raise ValueError("unexpected acquisition cost")
    record = {
        "basis": basis,
        "training_frames": len(train),
        "trace": [asdict(step) for step in design.trace],
        "satisfied": design.satisfied,
        "designs": {"adaptive": {"ids": list(design.indices), "pairs": reader.pairs}},
    }
    return frames, design, record


def bound_audit(columns, ids, gram):
    """Test the raw training projection bound after acquisition and before regression scoring."""
    b, residual = _projection(columns, ids)
    i, j = np.triu_indices(len(b), 1)
    error = gram[i, j] - b[i] @ b[j].swapaxes(1, 2)
    norms = np.linalg.svd(error, compute_uv=False)[:, 0]
    excess = norms - np.sqrt(residual[i] * residual[j])
    if not np.isfinite(excess).all() or excess.max() > 1e-9:
        raise ValueError("raw training projection bound violated")
    return {
        "pairs_checked": len(i),
        "rho": float(residual.max()),
        "max_block_error": float(norms.max()),
        "max_bound_excess": float(excess.max()),
    }


def fit_comparison(train, frames, design, record):
    """Read all pairs only after the acquisition decision is frozen."""
    ops = SPARSE["operator_fits"](train, frames, design.columns)
    ids = list(design.indices)
    models = {}
    info = record["designs"]

    def add(name, chosen, columns):
        fits = {
            (k, a): fit_sparse_transport(train, columns[:, :, :k, :k], chosen, a) for k, a in ops
        }
        models[name] = {key: fit.transport for key, fit in fits.items()}
        info[name] = {
            "ids": chosen,
            "pairs": fits[3, 0].distinct_pairs,
            "axis_ratio": fits[3, 0].axis_ratio,
            "ranks": {f"{k}/{a}": fit.rank for (k, a), fit in fits.items()},
        }

    add("adaptive", ids, design.columns)
    add("preceding", ids[:-1], design.columns[:, :-1])
    gram = singlet_gram(frames)
    if not np.allclose(gram[:, ids], design.columns, atol=1e-10, rtol=0):
        raise ValueError("incremental columns disagree with dense comparison")
    record["bound_audit"] = {
        str(k): bound_audit(design.columns[:, :, :k, :k], ids, gram[:, :, :k, :k])
        for k in D["SIZES"]
    }
    for m in sorted({9, 11, len(ids)}):
        fixed = select_landmarks(train, [0, 1, 2], m)
        add(f"selected{m}", fixed, gram[:, fixed])
    models["dense"] = {(k, a): fit_transport(train, gram[:, :, :k, :k], a) for k, a in ops}
    info["dense"] = {"pairs": len(train) * (len(train) - 1) // 2}
    return ops, models


def mesh_paths(paths, n):
    """Require equal labeled bond increments on both meshes, including closure."""
    mesh = {name: xyz[:: MESHES[0] // n] for name, xyz in paths.items()}
    steps = []
    for bond, _ in PATHS["CASES"]:
        pair = []
        for family, expected in PATHS["FAMILIES"].items():
            xyz = mesh[f"{family}-{bond}"]
            if len(xyz) != n or FROZEN["winding"](xyz) != expected:
                raise ValueError("changed mesh size or winding")
            lengths = FROZEN["bonds"](xyz)
            pair.append(np.roll(lengths, -1, axis=0) - lengths)
        steps.append(pair)
    delta = np.asarray(steps)
    mismatch = float(np.max(np.abs(delta[:, 0] - delta[:, 1])))
    if mismatch > PATHS["STEP_ATOL"]:
        raise ValueError("unmatched mesh increments")
    return mesh, {
        "rms_bond_step_angstrom": float(np.sqrt(np.mean(np.sum(delta**2, axis=-1)))),
        "step_mismatch_angstrom": mismatch,
    }


def evaluate(ops, models, paths, basis, backend, n):
    mesh, stats = mesh_paths(paths, n)
    rows = {}
    for name, xyz in mesh.items():
        phase = math.pi * FROZEN["winding"](xyz)
        predicted = SPARSE["predict"](ops, models, xyz)
        ref = D["physical_reference"](xyz, basis)
        row = SPARSE["assess"](predicted, ref, phase)
        row["physical_topology"] = D["topology"](ref[0], ref[2], phase)
        if backend:
            other = D["DEV10"]["physical_loop"](backend, xyz, name)[-1]
            diff = D["max_difference"](other.numpy(), ref[-1].numpy())
            if diff > D["GATES"]["reference_atol_e_bohr"]:
                raise ValueError("independent determinant FCI disagreement")
            row["fci_max_abs_e_bohr"] = diff
        rows[name] = row
    groups = {"pooled": FROZEN["group_summary"](rows, models)}
    for family in PATHS["FAMILIES"]:
        subset = {key: row for key, row in rows.items() if key.startswith(f"{family}-")}
        groups[family] = FROZEN["group_summary"](subset, models)
    failed = {
        label: [
            f"{group}/{k}"
            for group, cutoffs in groups.items()
            for k, entries in cutoffs.items()
            if not entries[label]["retained"]
        ]
        for label in models
        if label != "dense"
    }
    return {
        **stats,
        "paths": rows,
        "groups": groups,
        "failures": failed,
        "physical_pass": all(row["passed"] for row in rows.values()),
    }


def benchmark(train, paths, basis, check_fci=False):
    frames, design, record = acquire(train, basis)
    if not design.satisfied:
        raise ValueError("landmark cap reached without satisfying the training target")
    operators, models = fit_comparison(train, frames, design, record)
    backend = None
    if check_fci:
        backend = FCIDipoleBackend(
            basis=basis, n_states=4, charge=1, conv_tol=1e-11, max_orbitals=8
        )
    record["meshes"] = {
        str(n): evaluate(operators, models, paths, basis, backend, n) for n in MESHES
    }
    record["physical_pass"] = all(t["physical_pass"] for t in record["meshes"].values())
    return record


def compact(results):
    """Regression rows contain worst optical error, loss MAE, normalized MAE and angle."""
    metrics = ("worst", "loss_mae", "normalized_loss_mae", "spectrum_rad")
    output = {}
    for result in results:
        design = result["designs"]["adaptive"]
        meshes = {}
        for n, mesh in result["meshes"].items():
            groups = {}
            for name, cutoffs in mesh["groups"].items():
                groups[name] = {
                    k: {label: [row[key] for key in metrics] for label, row in models.items()}
                    for k, models in cutoffs.items()
                }
            meshes[n] = {"failures": mesh["failures"], "groups": groups}
        output[result["basis"]] = {"ids": design["ids"], "pairs": design["pairs"], "meshes": meshes}
    return output


def run(acquire_only=False, check_fci=False):
    if acquire_only:
        # Generate training positions only. Do not even construct the new benchmark paths.
        train = D["DEV11"]["split_geometries"]()[0]
        results = [acquire(train, b)[2] for b in FROZEN["BASES"]]
    else:
        train, paths = PATHS["geometry_split"]()
        results = [benchmark(train, paths, b, check_fci) for b in FROZEN["BASES"]]
    sources = FROZEN["source_hashes"]()
    for path in (Path(__file__), HERE / "h3plus_matched_paths.py"):
        sources[f"examples/{path.name}"] = sha256(path.read_bytes()).hexdigest()
    report = {
        "schema": "generaldia.h3plus-acquisition.v1"
        if acquire_only
        else "generaldia.h3plus-adaptive.v1",
        "tolerance": DEFAULT_TOLERANCE,
        "cap": CAP,
        "tie_atol": TIE_ATOL,
        "rank_rtol": RANK_RTOL,
        "axis_floor": MIN_AXIS_RATIO,
        "ordered_train_bonds_sha256": FROZEN["fingerprint"](train),
        "versions": {p: version(p) for p in ("numpy", "pyscf", "torch", "generaldia")},
        "python": platform.python_version(),
        "source_sha256": sources,
        "results": results,
        "acquisition_pass": all(r["satisfied"] for r in results),
    }
    if not acquire_only:
        report.update(
            physical_pass=all(r["physical_pass"] for r in results),
            primary_edges=MESHES[0],
            mesh_edges=MESHES,
            test_path_order=list(paths),
            finest_paths_angstrom={name: x.tolist() for name, x in paths.items()},
            ordered_test_bonds_sha256=PATHS["PATHS_HASH"],
            anchors_angstrom=D["ANCHORS"],
            retention_limits=FROZEN["LIMITS"],
            physical_gates=D["GATES"],
            fci_checked=check_fci,
        )
        for label, n in zip(("primary_retained", "stress_retained"), MESHES, strict=True):
            report[label] = all(not r["meshes"][str(n)]["failures"]["adaptive"] for r in results)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acquire-only", action="store_true", help="exclude dense and test labels")
    parser.add_argument("--check-fci", action="store_true", help="check both meshes and directions")
    parser.add_argument("--summary", action="store_true", help="emit the regression fixture")
    args = parser.parse_args()
    if args.acquire_only and (args.check_fci or args.summary):
        parser.error("--acquire-only excludes --check-fci and --summary")
    report = run(args.acquire_only, args.check_fci)
    passed = report["acquisition_pass"] and report.get("physical_pass", True)
    output = compact(report["results"]) if args.summary and passed else report
    print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
