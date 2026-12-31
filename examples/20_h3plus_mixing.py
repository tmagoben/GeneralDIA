"""Fit A1-E mixing on equilateral-to-distorted H3+ pairs and test unseen loops."""

from __future__ import annotations

import argparse
import json
import math
import platform
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from generaldia.electronic_structure.fci_dipoles import FCIDipoleBackend
from generaldia.electronic_structure.h3plus_ci import ATOMIC_NUMBERS, h3plus_triangle
from generaldia.h3plus_mixing import H3PlusMixedModel, dipole_weighted_overlap, fit_h3plus_mixing
from generaldia.h3plus_model import h3plus_bonds
from generaldia.h3plus_optics import H3PlusOpticalModel, mean_gap_oscillator
from generaldia.topology import closed_loop_overlaps, wilson_loop

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "tests/goldens/h3plus_learned_optics.json"
GATES = {
    "energy_max_hartree": 0.005,
    "line_tensor_max_e2_bohr2": 5e-4,
    "oscillator_max": 3e-4,
    "centered_oscillator_max": 5e-5,
    "minimum_ground_overlap": 0.95,
    "minimum_isolation_hartree": 1e-3,
    "minimum_pair_gap_hartree": 1e-4,
    "minimum_berry_link": 0.65,
    "phase_error_radians": 0.06,
    "training_relative_error": 0.05,
    "path_relative_error": 0.10,
    "minimum_vector_cosine": 0.98,
    "max_component_error_e_bohr": 0.0015,
    "minimum_reference_norm_e_bohr": 1e-5,
    "minimum_coupling_hartree": 1e-4,
    "control_match": 1e-10,
}


def aligned_triangle(bond, x, y):
    """Remove orientation changes by proper in-plane alignment to a labeled equilateral."""
    xyz = h3plus_triangle(bond, x, y)
    anchor = h3plus_triangle(bond)
    u, _, vh = np.linalg.svd(xyz[:, :2].T @ anchor[:, :2])
    if np.linalg.det(u @ vh) < 0:
        raise ValueError("alignment reversed orientation")
    xyz[:, :2] = xyz[:, :2] @ u @ vh
    return xyz


def geometry_keys(xyz):
    bonds = h3plus_bonds(torch.from_numpy(xyz)).numpy()
    return {tuple(row) for row in np.sort(bonds, axis=1).round(9)}


def split_geometries():
    """Use dev9 training shapes as spoke endpoints and reserve two new mean lengths."""
    pairs = np.stack(
        [
            [h3plus_triangle(b), aligned_triangle(b, r * math.cos(a), r * math.sin(a))]
            for b in (0.85, 0.875, 0.90)
            for r in (0.03, 0.06, 0.09)
            for a in 0.17 + np.arange(4) * math.pi / 6
        ]
    )
    paths = {}
    for b in (0.86, 0.89):
        for name, rx, ry, offset in (
            ("circle", 0.052, 0.052, 0.0),
            ("ellipse", 0.064, 0.044, 0.0),
            ("displaced", 0.017, 0.017, 0.054),
        ):
            paths[f"{name}-{b}"] = np.stack(
                [
                    aligned_triangle(b, offset + rx * math.cos(a), ry * math.sin(a))
                    for a in 0.11 + np.arange(16) * math.pi / 8
                ]
            )
    heldout = np.concatenate(list(paths.values()))
    if len(geometry_keys(heldout)) != len(heldout) or geometry_keys(heldout) & geometry_keys(
        pairs.reshape(-1, 3, 3)
    ):
        raise ValueError("duplicate or leaked geometry in mixing benchmark")
    return pairs, paths


def optical_models(basis):
    saved = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    if not saved["pass"] or basis not in ("sto-3g", "6-31g"):
        raise ValueError("expected a passing dev9 checkpoint and supported basis")
    runs = next(b["runs"] for b in saved["results"] if b["basis"] == basis)
    if [run["seed"] for run in runs] != [0, 7, 23]:
        raise ValueError("missing dev9 seeds")
    for run in runs:
        model = H3PlusOpticalModel()
        state = model.state_dict()
        for name, _ in model.named_parameters():
            state[name] = torch.tensor(run["coefficients"][name], dtype=torch.float64)
        model.load_state_dict(state)
        yield run["seed"], model


def molecular_data(path):
    e = path.energies
    if torch.diff(e, dim=-1)[:, [0, 2]].min() < GATES["minimum_isolation_hartree"]:
        raise ValueError("physical pair not isolated")
    return e, torch.stack([s.dipole_matrix_elements[:, 0, 1:3] for s in path])


def spoke_data(backend, pairs):
    path = backend.calculate_path(ATOMIC_NUMBERS, pairs.reshape(-1, 3, 3), path_id="training")
    _, d = molecular_data(path)
    # Every second adjacency is a link between different examples. Discard it.
    s = path.adjacent_overlaps[::2, :3, :3]
    target = dipole_weighted_overlap(
        s, d[1::2], minimum_ground_overlap=GATES["minimum_ground_overlap"]
    )
    return target, float(s[:, 0, 0].abs().min()), path.metadata


def physical_loop(backend, xyz, name):
    loop = backend.calculate_loop(ATOMIC_NUMBERS, xyz, path_id=name)
    e, d = molecular_data(loop.path)
    s = loop.cyclic_overlaps[:, :3, :3]
    # Opposite directions use adjoint overlaps and the other endpoint's dipoles.
    links = torch.stack((s, s.mH))
    moments = torch.stack((d.roll(-1, 0), d))
    target = dipole_weighted_overlap(
        links, moments, minimum_ground_overlap=GATES["minimum_ground_overlap"]
    )
    if target.norm(dim=-1).min() < GATES["minimum_reference_norm_e_bohr"]:
        raise ValueError("reference link too small for a directional comparison")
    return torch.from_numpy(xyz), s, e, d, target


def weakest_link(links):
    return float(links.diagonal(dim1=-2, dim2=-1)[:, 1:3].abs().min())


def berry_phases(links):
    return [
        wilson_loop(
            links[:, k : k + 1, k : k + 1], minimum_link_singular_value=GATES["minimum_berry_link"]
        ).berry_phase
        for k in (1, 2)
    ]


def directed_vectors(model, x):
    y = x.roll(-1, 0)
    return torch.stack((model.link_vector(x, y), model.link_vector(y, x)))


def max_abs(values):
    return float(values.abs().max())


def relative(pred, target):
    return (pred - target).flatten(1).norm(dim=1) / target.flatten(1).norm(dim=1)


def static_predictions(model, x):
    h, g, d = model(x)
    e, frame = torch.linalg.eigh(h)
    moments = d @ frame[:, :, 1:]
    q = moments @ moments.mT
    f = (2 / 3) * ((e[:, 1:] - e[:, :1]) * moments.square().sum(1)).sum(1)
    return h, e, q, f, closed_loop_overlaps(frame), (g * g.roll(-1, 0)).sum(-1)


@torch.no_grad()
def evaluate_path(models, reference, *, expected_phase):
    model, flipped, spectator = models
    x, s, e, d, target = reference
    h, energies, q, f, links, overlap = static_predictions(model, x)
    pred, wrong, zero = [directed_vectors(m, x) for m in models]
    rel = relative(pred, target)
    cosine = torch.nn.functional.cosine_similarity(pred, target, dim=-1)
    coupling = ((h @ model.a) @ model.optical.hamiltonian.e_projector).norm(dim=-1)
    phases = {"physical": berry_phases(s), "mixed": berry_phases(links)}
    min_berry_link = min(weakest_link(s), weakest_link(links))
    match = [max_abs(pred + wrong), max_abs(zero)]
    for label, control in (("reversed_sign", flipped), ("spectator", spectator)):
        _, ec, qc, fc, lc, oc = static_predictions(control, x)
        phases[label] = berry_phases(lc)
        min_berry_link = min(min_berry_link, weakest_link(lc))
        match.extend([max_abs(energies - ec), max_abs(q - qc), max_abs(f - fc)])
        if label == "reversed_sign":
            match.append(max_abs(oc - overlap))
    ref_f = (2 / 3) * ((e[:, 1:3] - e[:, :1]) * d.square().sum(1)).sum(1)
    ref_q = d @ d.mT
    min_gap = min(float((a[:, 2] - a[:, 1]).min()) for a in (e, energies))
    errors = {
        "centered_oscillator_max": max_abs(
            (f - mean_gap_oscillator(energies, q)) - (ref_f - mean_gap_oscillator(e, ref_q))
        ),
        "energy_max_hartree": max_abs(energies - e[:, :3]),
        "line_tensor_max_e2_bohr2": max_abs(q - ref_q),
        "oscillator_max": max_abs(f - ref_f),
    }
    checks = {
        "relative_error": float(rel.max()) <= GATES["path_relative_error"],
        "direction": float(cosine.min()) >= GATES["minimum_vector_cosine"],
        "absolute_error": max_abs(pred - target) <= GATES["max_component_error_e_bohr"],
        "nonzero_mixing": float(coupling.min()) >= GATES["minimum_coupling_hartree"],
        "control_identities": max(match) <= GATES["control_match"],
        "spectator_rejected": float(relative(zero, target).min()) > GATES["path_relative_error"],
        "sign_rejected": float(relative(wrong, target).min()) > GATES["path_relative_error"],
        "berry_phases": all(
            abs(abs(v) - expected_phase) <= GATES["phase_error_radians"]
            for values in phases.values()
            for v in values
        ),
        "resolved_pair": min_gap >= GATES["minimum_pair_gap_hartree"],
        "model_isolation": float((energies[:, 1] - energies[:, 0]).min())
        >= GATES["minimum_isolation_hartree"],
        "dev9_static_errors": all(errors[k] <= GATES[k] for k in errors),
    }
    return {
        "forward_reverse_relative_errors": rel.tolist(),
        "reversed_sign_errors": relative(wrong, target).tolist(),
        "spectator_errors": relative(zero, target).tolist(),
        "min_cosine": float(cosine.min()),
        "max_error_e_bohr": max_abs(pred - target),
        "min_coupling_hartree": float(coupling.min()),
        "max_coupling_hartree": float(coupling.max()),
        "min_ground_overlap": float(s[:, 0, 0].abs().min()),
        "min_model_ground_overlap": float(overlap.abs().min()),
        "min_berry_link": min_berry_link,
        "min_pair_gap_hartree": min_gap,
        "min_physical_isolation_hartree": float(torch.diff(e, dim=-1)[:, [0, 2]].min()),
        # A normalized ratio cannot measure components outside the retained manifold.
        "max_forward_omitted_ground_weight": float((1 - s[:, 0, :].abs().square().sum(-1)).max()),
        "max_ground_overlap_magnitude_error": max_abs(s[:, 0, 0].abs() - overlap.abs()),
        "berry_phases_radians": phases,
        "max_control_residual": max(match),
        "static_errors": errors,
        "checks": checks,
        "pass": all(checks.values()),
    }


def run_benchmark(basis):
    pairs, geometries = split_geometries()
    backend = FCIDipoleBackend(basis=basis, charge=1, n_states=4, conv_tol=1e-11, max_orbitals=8)
    target, minimum, metadata = spoke_data(backend, pairs)
    fits = [
        (seed, fit_h3plus_mixing(optical, torch.from_numpy(pairs[:, 1]), target))
        for seed, optical in optical_models(basis)
    ]
    references = {name: physical_loop(backend, xyz, name) for name, xyz in geometries.items()}
    runs = []
    for seed, fit in fits:
        flipped = deepcopy(fit.model)
        with torch.no_grad():
            flipped.coefficients.neg_()
        models = fit.model, flipped, H3PlusMixedModel(fit.model.optical)
        results = {
            name: evaluate_path(
                models, ref, expected_phase=0 if name.startswith("displaced") else math.pi
            )
            for name, ref in references.items()
        }
        runs.append(
            {
                "seed": seed,
                "coefficients": fit.model.coefficients.detach().tolist(),
                "training_relative_error": fit.relative_error,
                "condition_number": fit.condition_number,
                "paths": results,
                "pass": fit.relative_error <= GATES["training_relative_error"]
                and all(p["pass"] for p in results.values()),
            }
        )
    return {
        "basis": basis,
        "backend": metadata,
        "minimum_spoke_overlap": minimum,
        "geometry_sha256": {
            name: sha256(x.astype("<f8").tobytes()).hexdigest()
            for name, x in {"pairs": pairs, **geometries}.items()
        },
        "training_pairs": len(pairs),
        "heldout_geometries": sum(map(len, geometries.values())),
        "training_vectors_e_bohr": target.tolist(),
        "physical_vectors_e_bohr": {name: ref[-1].tolist() for name, ref in references.items()},
        "runs": runs,
        "pass": all(r["pass"] for r in runs),
    }


def replay_snapshot(report):
    """Keep the fit inputs, measured closing links and worst errors of every fit."""
    compact = deepcopy(report)
    compact["schema"] = "generaldia.h3plus-mixing.replay.v1"
    for result in compact["results"]:
        vectors = result.pop("physical_vectors_e_bohr")
        result["closing_vectors_e_bohr"] = {
            name: [direction[-1] for direction in pair] for name, pair in vectors.items()
        }
        for run in result["runs"]:
            paths = run.pop("paths").values()
            run["worst_relative_error"] = max(
                max(p["forward_reverse_relative_errors"]) for p in paths
            )
            run["min_cosine"] = min(p["min_cosine"] for p in paths)
            run["max_omitted_ground_weight"] = max(
                p["max_forward_omitted_ground_weight"] for p in paths
            )
            run["min_sign_error"] = min(min(p["reversed_sign_errors"]) for p in paths)
    return compact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="emit the compact replay fixture")
    args = parser.parse_args()
    files = [
        CHECKPOINT,
        Path(__file__),
        ROOT / "generaldia/h3plus_mixing.py",
        ROOT / "generaldia/h3plus_model.py",
        ROOT / "generaldia/h3plus_optics.py",
        ROOT / "generaldia/topology.py",
        ROOT / "generaldia/electronic_structure/h3plus_ci.py",
        ROOT / "generaldia/electronic_structure/fci_dipoles.py",
    ]
    results = [run_benchmark(b) for b in ("sto-3g", "6-31g")]
    passed = (
        all(r["pass"] for r in results)
        and results[0]["geometry_sha256"] == results[1]["geometry_sha256"]
    )
    report = {
        "schema": "generaldia.h3plus-mixing.v1",
        "environment": {
            "python": platform.python_version(),
            **{k: version(k) for k in ("generaldia", "torch", "pyscf", "numpy")},
        },
        "source_sha256": {
            str(p.resolve().relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in files
        },
        "gates": GATES,
        "results": results,
        "pass": passed,
    }
    if args.replay and passed:
        report = replay_snapshot(report)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
