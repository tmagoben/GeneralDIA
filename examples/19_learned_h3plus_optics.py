"""Fit H3+ optical data and test the relative Hamiltonian/dipole alignment.

Run with OMP_NUM_THREADS=1. Training uses PySCF FCI transition densities.
Evaluation uses independent dense singlet diagonalization with PySCF AO integrals.
"""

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
from generaldia.electronic_structure.h3plus_band import ao_reference
from generaldia.electronic_structure.h3plus_ci import ATOMIC_NUMBERS, h3plus_triangle
from generaldia.h3plus_model import h3plus_bonds
from generaldia.h3plus_optics import fit_h3plus_optics, mean_gap_oscillator
from generaldia.transition_band import transition_band

GATES = {
    "energy_max_hartree": 0.005,
    "line_tensor_max_e2_bohr2": 5e-4,
    "oscillator_max": 3e-4,
    "centered_oscillator_max": 5e-5,
    "minimum_external_gap_hartree": 1e-3,
    "minimum_split_hartree": 1e-4,
    "center_gap_hartree": 1e-8,
    "control_match": 1e-10,
}
SEEDS = (0, 7, 23)


def geometry_keys(xyz):
    bonds = h3plus_bonds(torch.as_tensor(xyz)).numpy()
    return {tuple(row) for row in np.sort(bonds, axis=1).round(9)}


def split_geometries():
    """One representative per dev7 training orbit. Hold out two fresh mean bonds."""
    train = np.stack(
        [
            h3plus_triangle(bond, radius * math.cos(a), radius * math.sin(a))
            for bond in (0.85, 0.875, 0.90)
            for radius in (0.03, 0.06, 0.09)
            for a in 0.17 + np.arange(4) * math.pi / 6
        ]
    )
    paths = {"centers": np.stack([h3plus_triangle(b) for b in (0.8575, 0.8925)])}
    for bond in (0.8575, 0.8925):
        for name, x, y, offset in (
            ("circle", 0.07, 0.07, 0.0),
            ("ellipse", 0.065, 0.04, 0.0),
            ("displaced", 0.018, 0.018, 0.055),
        ):
            paths[f"{name}-{bond}"] = np.stack(
                [
                    h3plus_triangle(bond, offset + x * math.cos(a), y * math.sin(a))
                    for a in 0.11 + np.arange(16) * math.pi / 8
                ]
            )
    training_keys = geometry_keys(train)
    if len(training_keys) != len(train) or training_keys & geometry_keys(
        np.concatenate(list(paths.values()))
    ):
        raise ValueError("duplicate training shape or leakage into held-out paths")
    return train, paths


def training_data(xyz, basis):
    backend = FCIDipoleBackend(basis=basis, charge=1, n_states=4, conv_tol=1e-11, max_orbitals=8)
    path = backend.calculate_path(ATOMIC_NUMBERS, xyz, path_id="optical-training")
    energies = path.energies
    isolation = float(torch.diff(energies, dim=-1)[:, [0, 2]].min())
    if isolation < GATES["minimum_external_gap_hartree"]:
        raise ValueError("training doublet is not isolated")
    labels = [
        transition_band(sample.dipole_matrix_elements[:, 0, 1:3].numpy(), np.diag(e[1:3] - e[0]))
        for sample, e in zip(path, energies.numpy(), strict=True)
    ]
    q = np.stack([obs.tensor for obs in labels])
    if np.max(np.abs(q.imag)) > 1e-10:
        raise ValueError("training requires real line tensors")
    data = (
        torch.from_numpy(xyz),
        energies[:, :3],
        torch.from_numpy(q.real),
        torch.tensor([obs.oscillator for obs in labels], dtype=torch.float64),
    )
    return data, path.metadata, isolation


def heldout_data(xyz, basis):
    """Sum explicit lines independently of the training observable code."""
    energies, moments = zip(*(ao_reference(p, basis) for p in xyz), strict=True)
    e = torch.from_numpy(np.stack(energies)[:, :4])
    vectors = torch.from_numpy(np.stack(moments)[:, :, 0, 1:3]).mT
    lines = vectors.unsqueeze(-1) * vectors.unsqueeze(-2)
    f = (2 / 3) * ((e[:, 1:3] - e[:, :1]) * vectors.square().sum(-1)).sum(-1)
    return torch.from_numpy(xyz), e, lines, f


def max_abs(x):
    return float(x.abs().max())


@torch.no_grad()
def evaluate_path(model, flipped, reference, *, centers):
    xyz, e, lines, f = reference
    q = lines.sum(1)
    h = model.hamiltonian.from_positions(xyz)
    energy, frame = torch.linalg.eigh(h)
    predicted_q, predicted_f = model(xyz)
    wrong_energy = torch.linalg.eigvalsh(flipped.hamiltonian.from_positions(xyz))
    wrong_q, wrong_f = flipped(xyz)
    signal = f - mean_gap_oscillator(e, q)
    predicted_signal = predicted_f - mean_gap_oscillator(energy, predicted_q)
    isolation = float(
        torch.stack([e[:, 1] - e[:, 0], e[:, 3] - e[:, 2], energy[:, 1] - energy[:, 0]]).min()
    )
    gaps = torch.stack([e[:, 2] - e[:, 1], energy[:, 2] - energy[:, 1]])
    gap_ok = (
        max_abs(gaps) <= GATES["center_gap_hartree"]
        if centers
        else float(gaps.min()) >= GATES["minimum_split_hartree"]
    )
    errors = {
        "energy_max_hartree": max_abs(energy - e[:, :3]),
        "line_tensor_max_e2_bohr2": max_abs(predicted_q - q),
        "oscillator_max": max_abs(predicted_f - f),
        "centered_oscillator_max": max_abs(predicted_signal - signal),
    }
    control = {
        "energy_change_hartree": max_abs(wrong_energy - energy),
        "line_tensor_change_e2_bohr2": max_abs(wrong_q - predicted_q),
        "oscillator_max": max_abs(wrong_f - f),
    }
    checks = {name: value <= GATES[name] for name, value in errors.items()}
    checks.update(
        {
            "isolated": isolation >= GATES["minimum_external_gap_hartree"],
            "doublet_gap": gap_ok,
            "control_same_energies": control["energy_change_hartree"] <= GATES["control_match"],
            "control_same_tensor": control["line_tensor_change_e2_bohr2"] <= GATES["control_match"],
            "control_oscillator_as_expected": (control["oscillator_max"] <= GATES["oscillator_max"])
            == centers,
        }
    )
    # Diagnostic only. Individual lines are undefined inside an exact doublet.
    line_error = None
    if not centers and gap_ok:
        amplitude = (model.transition_matrix(xyz) @ frame[:, :, 1:]).mT
        line_error = max_abs(amplitude.unsqueeze(-1) * amplitude.unsqueeze(-2) - lines)
    return {
        "points": len(xyz),
        "min_isolation_hartree": isolation,
        "min_pair_gap_hartree": float(gaps.min()),
        "max_pair_gap_hartree": float(gaps.max()),
        "errors": errors,
        "flipped": control,
        "resolved_line_max_e2_bohr2": line_error,
        "checks": checks,
        "pass": all(checks.values()),
    }


def evaluate_fit(fit, references):
    flipped = deepcopy(fit.model)
    with torch.no_grad():
        flipped.hamiltonian.splitting_coefficients.neg_()
    paths = {
        name: evaluate_path(fit.model, flipped, data, centers=name == "centers")
        for name, data in references.items()
    }
    return {
        "seed": fit.seed,
        "splitting_multiplier": fit.splitting_multiplier,
        "training_centered_mae": {"selected": fit.selected_mae, "flipped": fit.rejected_mae},
        "coefficients": {k: v.detach().tolist() for k, v in fit.model.named_parameters()},
        "paths": paths,
        "pass": all(p["pass"] for p in paths.values()),
    }


def run_benchmark(basis):
    if basis not in ("sto-3g", "6-31g"):
        raise ValueError("expected sto-3g or 6-31g")
    train, paths = split_geometries()
    data, metadata, isolation = training_data(train, basis)
    fits = [fit_h3plus_optics(*data, seed=seed) for seed in SEEDS]
    references = {name: heldout_data(xyz, basis) for name, xyz in paths.items()}
    runs = [evaluate_fit(fit, references) for fit in fits]
    return {
        "basis": basis,
        "training_backend": metadata,
        "minimum_training_isolation_hartree": isolation,
        "training_shapes": len(train),
        "heldout_shapes": len(geometry_keys(np.concatenate(list(paths.values())))),
        "geometry_sha256": {
            name: sha256(xyz.astype("<f8").tobytes()).hexdigest()
            for name, xyz in {"training": train, **paths}.items()
        },
        "runs": runs,
        "pass": all(run["pass"] for run in runs),
    }


def summarize(report):
    """Retain every fitted coefficient and worst error across paths for offline replay."""
    compact = deepcopy(report)
    compact["schema"] = "generaldia.learned-h3plus-optics.summary.v1"
    for result in compact["results"]:
        for run in result["runs"]:
            paths = run.pop("paths")
            run["errors"] = {
                key: max(p["errors"][key] for p in paths.values())
                for key in paths["centers"]["errors"]
            }
            run["flipped_oscillator_max"] = max(
                p["flipped"]["oscillator_max"] for p in paths.values()
            )
            run["resolved_line_max_e2_bohr2"] = max(
                p["resolved_line_max_e2_bohr2"]
                for p in paths.values()
                if p["resolved_line_max_e2_bohr2"] is not None
            )
    return compact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary", action="store_true", help="print compact fitted models and maxima"
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sources = [
        "generaldia/h3plus_model.py",
        "generaldia/h3plus_optics.py",
        "generaldia/transition_band.py",
        "generaldia/electronic_structure/h3plus_ci.py",
        "generaldia/electronic_structure/fci_dipoles.py",
        "generaldia/electronic_structure/h3plus_band.py",
        "generaldia/electronic_structure/singlet_oracle.py",
        "examples/19_learned_h3plus_optics.py",
    ]
    results = [run_benchmark(basis) for basis in ("sto-3g", "6-31g")]
    passed = (
        all(r["pass"] for r in results)
        and results[0]["geometry_sha256"] == results[1]["geometry_sha256"]
    )
    report = {
        "schema": "generaldia.learned-h3plus-optics.v1",
        "scope": "H3+ singlet ground-to-pair transitions, held-out dense AO singlet oracle",
        "gates": GATES,
        "environment": {
            "python": platform.python_version(),
            **{k: version(k) for k in ("generaldia", "numpy", "torch", "pyscf")},
        },
        "source_sha256": {name: sha256((root / name).read_bytes()).hexdigest() for name in sources},
        "results": results,
        "pass": passed,
    }
    if args.summary and passed:
        report = summarize(report)
    print(json.dumps(report, allow_nan=False, indent=2, sort_keys=True))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
