"""Test learned H3+ frame overlaps with frozen dev11 operators and three anchors."""

from __future__ import annotations

import argparse
import json
import math
import platform
import runpy
from hashlib import sha256
from importlib.metadata import version
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from generaldia.electronic_structure.fci_dipoles import FCIDipoleBackend
from generaldia.electronic_structure.h3plus_frames import frame_overlap, singlet_frame
from generaldia.electronic_structure.h3plus_gram import singlet_gram
from generaldia.h3plus_transport import fit_transport

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT / "examples/21_h3plus_manifold.py"
DEV11 = runpy.run_path(str(PREVIOUS))
DEV10 = DEV11["DEV10"]
ANCHORS = DEV11["ANCHORS"]
SIZES = DEV11["SIZES"]
GATES = DEV11["GATES"]
MODES = ("identity", "orthogonal", "learned")


def new_paths():
    """Two tilted enclosing ellipses and two displaced loops with breathing motion."""
    paths = {}
    for bond, angle in ((0.864, 0.38), (0.886, -0.61)):
        c, s = math.cos(angle), math.sin(angle)
        for name, offset, rx, ry in (
            ("tilted", 0.0, 0.058, 0.039),
            ("displaced", 0.051, 0.019, 0.014),
        ):
            points = []
            for theta in 0.23 + np.arange(24) * math.pi / 12:
                r = bond + 0.003 * math.sin(2 * theta + angle)
                x, y = offset + rx * math.cos(theta), ry * math.sin(theta)
                points.append(DEV10["aligned_triangle"](r, c * x - s * y, s * x + c * y))
            paths[f"{name}-{bond}"] = np.stack(points)
    return paths


def split_geometries():
    train, original = DEV11["split_geometries"]()
    fresh = new_paths()
    keys = DEV10["geometry_keys"]
    unknown = np.concatenate([*original.values(), *fresh.values()])
    heldout = keys(unknown)
    if len(heldout) != len(unknown) or heldout & keys(train):
        raise ValueError("duplicate or leaked transport geometry")
    return train, {"original": original, "new": fresh}


def train_models(train, basis):
    frames = [singlet_frame(x, basis) for x in train]
    gram = singlet_gram(frames, max(SIZES))
    fits = {k: {} for k in SIZES}
    for i, bond in enumerate(ANCHORS):
        # The first three frames are equilateral, in the same order as example 21.
        operators, _ = DEV11["train_models"](frames[i], train, frames)
        for k in SIZES:
            fits[k][bond] = operators[k], fit_transport(train, gram[:, :, :k, :k], i)
    return fits


def predict(xyz, operators, transport):
    """Use identical energies, eigenvectors and dipoles in all three comparisons."""
    ops = operators.predict(xyz)
    e, v = np.linalg.eigh(ops[:, 0])
    vt = v.swapaxes(-1, -2)
    d = (vt[:, None] @ ops[:, 1:] @ v[:, None])[:, :, 0, 1:3]
    # Each [i] block represents i -> i+1 including last -> first.
    nxt = np.roll(v, -1, axis=0)
    link = transport.links(xyz, np.roll(xyz, -1, axis=0))
    u, _, vt_link = np.linalg.svd(link)
    return (
        e,
        d,
        {
            "identity": vt @ nxt,
            "orthogonal": vt @ (u @ vt_link) @ nxt,
            "learned": vt @ link @ nxt,
        },
    )


def physical_reference(xyz, basis):
    frames = [singlet_frame(p, basis) for p in xyz]
    s = np.stack([frame_overlap(f, frames[(i + 1) % len(frames)]) for i, f in enumerate(frames)])
    e = np.stack([f.energies for f in frames])
    d = np.stack([f.dipoles[:, 0, 1:3] for f in frames])
    for k in (1, *SIZES):
        if k < e.shape[1] and (e[:, k] - e[:, k - 1]).min() < GATES["minimum_isolation_hartree"]:
            raise ValueError("unresolved physical singlet boundary")
    target = DEV11["directed_vectors"](s[:, :3, :3], d)
    if float(target.norm(dim=-1).min()) < GATES["minimum_reference_norm_e_bohr"]:
        raise ValueError("unresolved physical direction")
    return e, d, s, target


def loss(s):
    """Ground-state projection deficit for both directions at the retained cutoff."""
    return 1 - np.stack([(v[:, 0, :] ** 2).sum(-1) for v in (s, s.swapaxes(-2, -1))])


def topology(e, links, expected):
    s = torch.from_numpy(links[:, :3, :3])
    phases = DEV10["berry_phases"](s)
    pair_gap = float((e[:, 2] - e[:, 1]).min())
    isolation = float(np.diff(e[:, :4], axis=1)[:, ::2].min())
    weakest = DEV10["weakest_link"](s)
    return {
        "phases_radians": phases,
        "minimum_pair_gap_hartree": pair_gap,
        "minimum_isolation_hartree": isolation,
        "minimum_berry_link": weakest,
        "pass": all(abs(abs(p) - expected) <= GATES["phase_error_radians"] for p in phases)
        and pair_gap >= GATES["minimum_pair_gap_hartree"]
        and isolation >= GATES["minimum_isolation_hartree"]
        and weakest >= GATES["minimum_berry_link"],
    }


def score(prediction, reference, phase):
    e, d, links = prediction
    ref_e, ref_d, ref_s, target = reference
    k = e.shape[1]
    ref_loss = loss(ref_s[:, :k, :k])
    static = DEV11["static_values"](e, d)
    for key, value in DEV11["static_values"](ref_e, ref_d).items():
        static[key] = float((static[key] - value).abs().max())
    rows = {}
    for mode, s in links.items():
        vectors = DEV11["directed_vectors"](s[:, :3, :3], d)
        rel = DEV10["relative"](vectors, target)
        cosine = float(torch.nn.functional.cosine_similarity(vectors, target, dim=-1).min())
        component = float((vectors - target).abs().max())
        topo = topology(e, s, phase)
        missing = loss(s)
        if np.min(missing) < -1e-10:
            raise ValueError("predicted links gain projection weight")
        rows[mode] = {
            "relative_errors": rel.tolist(),
            "vectors_e_bohr": vectors.tolist(),
            "minimum_cosine": cosine,
            "max_component_error_e_bohr": component,
            "minimum_ground_overlap": float(abs(s[:, 0, 0]).min()),
            "topology": topo,
            "omitted_weight": missing.tolist(),
            "omitted_weight_mae": float(np.abs(missing - ref_loss).mean()),
            "pass": topo["pass"]
            and float(rel.max()) <= GATES["path_relative_error"]
            and cosine >= GATES["minimum_vector_cosine"]
            and component <= GATES["max_component_error_e_bohr"],
        }
    return {
        "static_errors": static,
        "modes": rows,
        "pass": all(static[key] <= GATES[key] for key in static)
        and all(row["pass"] for row in rows.values()),
    }


def evaluate_path(name, xyz, fits, basis):
    # Freeze every prediction before computing physical overlaps on this path.
    predictions = {
        str(k): {a: predict(xyz, *models) for a, models in fits[k].items()} for k in SIZES
    }
    reference = physical_reference(xyz, basis)
    phase = 0 if name.startswith("displaced") else math.pi
    scores = {
        k: {a: score(pred, reference, phase) for a, pred in models.items()}
        for k, models in predictions.items()
    }
    e, _, s, target = reference
    topo = topology(e, s, phase)
    return {
        "physical_vectors_e_bohr": target.tolist(),
        "physical_topology": topo,
        "physical_omitted_weight": {str(k): loss(s[:, :k, :k]).tolist() for k in SIZES},
        "models": scores,
        "pass": topo["pass"] and all(r["pass"] for rows in scores.values() for r in rows.values()),
    }


def summarize(paths, k):
    """Score disagreement directly, so equal-sized errors cannot mask a direction change."""
    totals = {m: [] for m in MODES}
    spreads = {m: [] for m in MODES}
    deficits = {m: [] for m in MODES}
    for path in paths.values():
        target = np.asarray(path["physical_vectors_e_bohr"])
        norms = np.linalg.norm(target, axis=(1, 2))
        for mode in MODES:
            rows = [path["models"][str(k)][a]["modes"][mode] for a in ANCHORS]
            totals[mode].append([r["relative_errors"] for r in rows])
            deficits[mode].extend(r["omitted_weight_mae"] for r in rows)
            vectors = [np.asarray(r["vectors_e_bohr"]) for r in rows]
            spreads[mode].extend(
                np.linalg.norm(a - b, axis=(1, 2)) / norms for a, b in combinations(vectors, 2)
            )
    out = {}
    for mode in MODES:
        errors = np.array(totals[mode])
        out[mode] = {
            "worst_by_anchor": {a: float(errors[:, i].max()) for i, a in enumerate(ANCHORS)},
            "worst": float(errors.max()),
            "rms": float(np.mean(errors**2) ** 0.5),
            "max_anchor_disagreement": float(np.max(spreads[mode])),
            "omitted_weight_mae": float(np.mean(deficits[mode])),
        }
    out["improved"] = int((np.array(totals["learned"]) < np.array(totals["identity"])).sum())
    out["comparisons"] = int(np.size(totals["identity"]))
    return out


def run_benchmark(basis):
    train, splits = split_geometries()
    fits = train_models(train, basis)
    paths = {
        split: {name: evaluate_path(name, xyz, fits, basis) for name, xyz in batch.items()}
        for split, batch in splits.items()
    }
    summary = {
        split: {str(k): summarize(batch, k) for k in SIZES} for split, batch in paths.items()
    }
    return {
        "basis": basis,
        "training_frames": len(train),
        "geometry_sha256": {
            name: sha256(x.astype("<f8").tobytes()).hexdigest()
            for name, x in {"train": train, **splits["original"], **splits["new"]}.items()
        },
        "paths": paths,
        "summary": summary,
        "pass": all(p["pass"] for batch in paths.values() for p in batch.values()),
    }


def max_difference(a, b):
    x, y = np.asarray(a), np.asarray(b)
    if x.shape != y.shape or not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("expected matching finite reference data")
    return float(np.max(np.abs(x - y)))


def check_dev11(result, previous):
    """Verify every original physical vector and identity prediction before comparison."""
    original = result["paths"]["original"]
    if (
        not previous["pass"]
        or previous["basis"] != result["basis"]
        or (previous["paths"].keys() != original.keys())
    ):
        raise ValueError("expected a passing dev11 result for the same basis and original paths")
    for key in ("train", *original):
        if previous["geometry_sha256"][key] != result["geometry_sha256"][key]:
            raise ValueError("dev11 geometry mismatch")
    errors = []
    for name, path in original.items():
        old = previous["paths"][name]
        errors.append(
            max_difference(old["physical_vectors_e_bohr"], path["physical_vectors_e_bohr"])
        )
        for k in SIZES:
            for a in ANCHORS:
                ref = old["models_by_anchor_angstrom"][a][str(k)]
                current = path["models"][str(k)][a]["modes"]["identity"]
                errors.append(max_difference(ref["vectors_e_bohr"], current["vectors_e_bohr"]))
    if max(errors) > 1e-10:
        raise ValueError("dev11 vectors changed")
    return max(errors)


def check_fci(result):
    """Independently evaluate all new edges with the determinant-FCI backend."""
    backend = FCIDipoleBackend(
        basis=result["basis"], n_states=4, charge=1, conv_tol=1e-11, max_orbitals=8
    )
    errors = []
    for name, xyz in new_paths().items():
        target = DEV10["physical_loop"](backend, xyz, name)[-1]
        measured = result["paths"]["new"][name]["physical_vectors_e_bohr"]
        errors.append(max_difference(target.numpy(), measured))
    if max(errors) > GATES["reference_atol_e_bohr"]:
        raise ValueError("determinant-FCI reference mismatch")
    return max(errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-dev11", type=Path, help="compare with the full example 21 report")
    parser.add_argument(
        "--summary", action="store_true", help="emit the compact regression fixture"
    )
    parser.add_argument(
        "--check-fci", action="store_true", help="check all new paths against determinant FCI"
    )
    args = parser.parse_args()
    results = [run_benchmark(b) for b in ("sto-3g", "6-31g")]
    if args.check_dev11:
        old = json.loads(args.check_dev11.read_text(encoding="utf-8"))
        if not old["pass"] or old["schema"] != "generaldia.h3plus-manifold.v1":
            raise ValueError("expected the passing full dev11 report")
        for result in results:
            prev = next(r for r in old["results"] if r["basis"] == result["basis"])
            result["dev11_max_vector_difference_e_bohr"] = check_dev11(result, prev)
    if args.check_fci:
        for result in results:
            result["new_max_fci_difference_e_bohr"] = check_fci(result)
    passed = all(r["pass"] for r in results) and (
        results[0]["geometry_sha256"] == results[1]["geometry_sha256"]
    )
    files = [
        Path(__file__),
        PREVIOUS,
        DEV11["PREVIOUS"],
        *[
            ROOT / "generaldia" / f"{name}.py"
            for name in (
                "h3plus_manifold",
                "h3plus_transport",
                "h3plus_mixing",
                "h3plus_optics",
                "h3plus_model",
                "topology",
                "electronic_structure/h3plus_ci",
                "electronic_structure/h3plus_frames",
                "electronic_structure/h3plus_gram",
                "electronic_structure/singlet_oracle",
            )
        ],
    ]
    report = {
        "schema": "generaldia.h3plus-transport.v1",
        "gates": {key: value for key, value in GATES.items() if key != "replay_error_atol"},
        "environment": {
            "python": platform.python_version(),
            **{k: version(k) for k in ("generaldia", "torch", "pyscf", "numpy")},
        },
        "source_sha256": {
            p.resolve().relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest()
            for p in files
        },
        "results": results,
        "pass": passed,
    }
    if args.summary and passed:
        report = {r["basis"]: r["summary"] for r in results}
    print(json.dumps(report, allow_nan=False, indent=2, sort_keys=True))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
