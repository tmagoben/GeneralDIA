"""Compare three- and six-singlet fits on the same held-out H3+ links as dev10."""

from __future__ import annotations

import argparse
import json
import math
import platform
import runpy
from hashlib import sha256
from importlib.metadata import version
from itertools import permutations
from pathlib import Path

import numpy as np
import torch

from generaldia.electronic_structure.h3plus_ci import h3plus_triangle
from generaldia.electronic_structure.h3plus_frames import frame_overlap, singlet_frame
from generaldia.h3plus_manifold import MIN_SINGULAR, anchor_operators, fit_manifold
from generaldia.h3plus_mixing import H3PlusMixedModel, dipole_weighted_overlap
from generaldia.h3plus_optics import mean_gap_oscillator

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT / "examples/20_h3plus_mixing.py"
REPLAY = ROOT / "tests/goldens/h3plus_mixing_replay.json"
DEV10 = runpy.run_path(str(PREVIOUS))
SIZES = (3, 6)
PRIMARY = "0.875"
ANCHORS = ("0.850", PRIMARY, "0.900")
GATES = {
    key: value
    for key, value in DEV10["GATES"].items()
    if key not in {"training_relative_error", "minimum_coupling_hartree", "control_match"}
}
GATES.update(
    minimum_anchor_singular=MIN_SINGULAR, reference_atol_e_bohr=1e-7, replay_error_atol=1e-5
)


def split_geometries():
    """Use all labelings of the 36 training distortions and the three equilateral anchors."""
    pairs, paths = DEV10["split_geometries"]()
    ref = h3plus_triangle()[:, :2]
    batches = [np.stack([h3plus_triangle(b) for b in map(float, ANCHORS)])]
    for order in permutations(range(3)):
        xy = pairs[:, 1, list(order), :2]
        # Odd permutations reverse the planar orientation. Restore the labeled axes.
        u, _, vt = np.linalg.svd(xy.transpose(0, 2, 1) @ ref)
        batches.append(np.pad(xy @ u @ vt, ((0, 0), (0, 0), (0, 1))))
    train = np.concatenate(batches)
    keys = DEV10["geometry_keys"]
    if keys(train) != keys(pairs.reshape(-1, 3, 3)) or keys(train) & keys(
        np.concatenate(list(paths.values()))
    ):
        raise ValueError("dev10 training shapes changed or held-out shape leaked")
    return train, paths


def anchor_data(anchor, frames):
    return (
        np.stack([frame_overlap(anchor, f) for f in frames]),
        np.stack([f.energies for f in frames]),
        np.stack([f.dipoles for f in frames]),
    )


def train_models(anchor, train, frames):
    data = anchor_data(anchor, frames)
    models, diagnostics = {}, {}
    for k in SIZES:
        ops, floor = anchor_operators(*data, k)
        models[k] = fit_manifold(train, ops)
        e = data[1]
        diagnostics[str(k)] = {
            "minimum_anchor_singular": floor,
            "minimum_cutoff_gap_hartree": float((e[:, k] - e[:, k - 1]).min())
            if k < e.shape[1]
            else None,
            "condition_number": models[k].condition_number,
        }
    return models, diagnostics


def predicted_links(operators):
    """Diagonalize all K states, then take only the original three-state observables."""
    e, v = np.linalg.eigh(operators[:, 0])
    v = v[:, :, :3]
    d = (v[:, None].swapaxes(-1, -2) @ operators[:, 1:] @ v[:, None])[:, :, 0, 1:3]
    s = v.transpose(0, 2, 1) @ np.roll(v, -1, axis=0)
    return e, d, s


def directed_vectors(s, d):
    """Include both directions of every physical edge, including the closing edge."""
    s, d = torch.from_numpy(s), torch.from_numpy(d)
    return dipole_weighted_overlap(
        torch.stack((s, s.mT)),
        torch.stack((d.roll(-1, 0), d)),
        minimum_ground_overlap=GATES["minimum_ground_overlap"],
    )


def omitted_weight(full):
    """Physical ground-state projection losses at both ends of each edge."""
    s = np.stack((full, full.transpose(0, 2, 1)))
    weights = s[:, :, 0, :] ** 2
    losses = {
        key: 1 - weights[..., :k].sum(-1)
        for key, k in (("3", 3), ("6", 6), ("full", full.shape[-1]))
    }
    if (
        np.min(losses["full"]) < -1e-10
        or np.any(losses["full"] > losses["6"] + 1e-12)
        or not np.allclose(losses["3"] - losses["6"], weights[..., 3:6].sum(-1), rtol=0, atol=1e-12)
    ):
        raise ValueError("inconsistent physical projection weights")
    return {key: loss.tolist() for key, loss in losses.items()}


def static_values(e, d):
    e, d = torch.from_numpy(e[:, :3]), torch.from_numpy(d)
    q = d @ d.mT
    f = (2 / 3) * ((e[:, 1:3] - e[:, :1]) * d.square().sum(1)).sum(1)
    return {
        "energy_max_hartree": e,
        "line_tensor_max_e2_bohr2": q,
        "oscillator_max": f,
        "centered_oscillator_max": f - mean_gap_oscillator(e, q),
    }


def score(predicted, physical, target, polar, phase):
    e, d, s = predicted
    ref_e, ref_d, ref_s = physical
    pred = directed_vectors(s, d)
    rel = DEV10["relative"](pred, target)
    cosine = torch.nn.functional.cosine_similarity(pred, target, dim=-1)
    errors = static_values(e, d)
    for key, value in static_values(ref_e, ref_d).items():
        errors[key] = float((errors[key] - value).abs().max())
    links = [torch.from_numpy(v) for v in (ref_s, s)]
    phases = [DEV10["berry_phases"](v) for v in links]
    min_link = min(DEV10["weakest_link"](v) for v in links)
    min_pair = min(float((v[:, 2] - v[:, 1]).min()) for v in (ref_e, e))
    isolation = min(float(np.diff(v[:, :4], axis=1)[:, ::2].min()) for v in (ref_e, e))
    max_err = float((pred - target).abs().max())
    checks = {
        "static": all(errors[key] <= GATES[key] for key in errors),
        "relative": float(rel.max()) <= GATES["path_relative_error"],
        "direction": float(cosine.min()) >= GATES["minimum_vector_cosine"],
        "component": max_err <= GATES["max_component_error_e_bohr"],
        "gaps": min_pair >= GATES["minimum_pair_gap_hartree"]
        and isolation >= GATES["minimum_isolation_hartree"],
        "berry_links": min_link >= GATES["minimum_berry_link"],
        "phase": all(
            abs(abs(x) - phase) <= GATES["phase_error_radians"] for pair in phases for x in pair
        ),
    }
    return {
        "vectors_e_bohr": pred.tolist(),
        "relative_errors": rel.tolist(),
        "exact_anchor_vectors_e_bohr": polar.tolist(),
        "exact_anchor_relative_errors": DEV10["relative"](polar, target).tolist(),
        "fit_vs_exact_anchor_over_physical_norm": (
            (pred - polar).flatten(1).norm(dim=1) / target.flatten(1).norm(dim=1)
        ).tolist(),
        "static_errors": errors,
        "maximum_component_error_e_bohr": max_err,
        "minimum_cosine": float(cosine.min()),
        "minimum_berry_link": min_link,
        "minimum_pair_gap_hartree": min_pair,
        "minimum_isolation_hartree": isolation,
        "minimum_ground_overlap": float(np.abs(s[:, 0, 0]).min()),
        "berry_phases_radians": {"physical": phases[0], "predicted": phases[1]},
        "checks": checks,
        "pass": all(checks.values()),
    }


@torch.no_grad()
def dev10_models(basis, saved):
    models = {}
    for (seed, optical), run in zip(DEV10["optical_models"](basis), saved["runs"], strict=True):
        if seed != run["seed"] or not run["pass"]:
            raise ValueError("invalid dev10 checkpoint")
        model = H3PlusMixedModel(optical)
        model.coefficients.copy_(torch.tensor(run["coefficients"], dtype=torch.float64))
        models[str(seed)] = model
    return models


@torch.no_grad()
def evaluate_path(name, xyz, basis, anchors, fits, baseline, saved):
    # Generate all held-out predictions before computing any test labels.
    predictions = {
        bond: {k: predicted_links(model.predict(xyz)) for k, model in models.items()}
        for bond, models in fits.items()
    }
    frames = [singlet_frame(x, basis) for x in xyz]
    full = np.stack(
        [frame_overlap(a, b) for a, b in zip(frames, frames[1:] + frames[:1], strict=True)]
    )
    physical = (
        np.stack([f.energies for f in frames]),
        np.stack([f.dipoles[:, 0, 1:3] for f in frames]),
        full[:, :3, :3],
    )
    target = directed_vectors(physical[2], physical[1])
    if float(target.norm(dim=-1).min()) < GATES["minimum_reference_norm_e_bohr"]:
        raise ValueError("unresolved reference direction")
    closing_error = np.max(np.abs(target[:, -1].numpy() - saved["closing_vectors_e_bohr"][name]))
    dev10_errors = {
        seed: DEV10["relative"](
            DEV10["directed_vectors"](m, torch.from_numpy(xyz)), target
        ).tolist()
        for seed, m in baseline.items()
    }
    scores = {}
    for bond, anchor in anchors.items():
        data = anchor_data(anchor, frames)
        scores[bond] = {}
        for k in SIZES:
            # This diagnostic alone uses exact held-out transport. It never enters a fit.
            exact, floor = anchor_operators(*data, k)
            _, d, s = predicted_links(exact)
            row = score(
                predictions[bond][k],
                physical,
                target,
                directed_vectors(s, d),
                0 if name.startswith("displaced") else math.pi,
            )
            row["minimum_anchor_singular"] = floor
            scores[bond][str(k)] = row
    return {
        "models_by_anchor_angstrom": scores,
        "dev10_relative_errors": dev10_errors,
        "physical_vectors_e_bohr": target.tolist(),
        "closing_error_vs_dev10_e_bohr": float(closing_error),
        "minimum_physical_ground_overlap": float(np.abs(full[:, 0, 0]).min()),
        "omitted_weight": omitted_weight(full),
        "pass": bool(closing_error <= GATES["reference_atol_e_bohr"])
        and all(r["pass"] for models in scores.values() for r in models.values()),
    }


def summarize(paths, saved):
    rows = list(paths.values())
    baseline = {
        str(run["seed"]): max(max(row["dev10_relative_errors"][str(run["seed"])]) for row in rows)
        for run in saved["runs"]
    }
    replay_error = max(
        abs(baseline[str(run["seed"])] - run["worst_relative_error"]) for run in saved["runs"]
    )
    summary = {"dev10_worst_relative_error": max(baseline.values())}
    for bond in ANCHORS:
        suffix = "" if bond == PRIMARY else f"_anchor_{bond}"
        errors = {}
        for k in ("3", "6"):
            scores = [row["models_by_anchor_angstrom"][bond][k] for row in rows]
            errors[k] = np.array([r["relative_errors"] for r in scores])
            summary[f"worst_relative_error_{k}{suffix}"] = float(errors[k].max())
            summary[f"rms_relative_error_{k}{suffix}"] = float(np.sqrt(np.mean(errors[k] ** 2)))
            if bond == PRIMARY:
                summary[f"worst_exact_anchor_error_{k}"] = max(
                    max(r["exact_anchor_relative_errors"]) for r in scores
                )
                summary[f"worst_fit_vs_exact_anchor_{k}"] = max(
                    max(r["fit_vs_exact_anchor_over_physical_norm"]) for r in scores
                )
        summary[f"directions_improved{suffix}"] = int((errors["6"] < errors["3"]).sum())
    summary["directions_compared"] = 2 * len(rows)
    for k in ("3", "6", "full"):
        summary[f"mean_omitted_weight_{k}"] = float(
            np.mean([row["omitted_weight"][k] for row in rows])
        )
    summary["recovered_fraction"] = 1 - (
        summary["mean_omitted_weight_6"] / summary["mean_omitted_weight_3"]
    )
    return summary, replay_error


def run_benchmark(basis):
    train, paths = split_geometries()
    frames = [singlet_frame(x, basis) for x in train]
    # The first three training geometries are the labeled equilateral anchors.
    anchors = dict(zip(ANCHORS, frames[: len(ANCHORS)], strict=True))
    fits, diagnostics = {}, {}
    for bond, anchor in anchors.items():
        fits[bond], diagnostics[bond] = train_models(anchor, train, frames)
    replay = json.loads(REPLAY.read_text(encoding="utf-8"))
    saved = next(r for r in replay["results"] if r["basis"] == basis)
    if not replay["pass"] or not saved["pass"]:
        raise ValueError("expected a passing dev10 checkpoint")
    baseline = dev10_models(basis, saved)
    results = {
        name: evaluate_path(name, xyz, basis, anchors, fits, baseline, saved)
        for name, xyz in paths.items()
    }
    summary, replay_error = summarize(results, saved)
    return {
        "basis": basis,
        "training_shapes": len(DEV10["geometry_keys"](train)),
        "training_frames": len(train),
        "heldout_geometries": sum(map(len, paths.values())),
        "primary_anchor_angstrom": float(PRIMARY),
        "anchor_energies_hartree": {bond: a.energies.tolist() for bond, a in anchors.items()},
        "geometry_sha256": {
            name: sha256(x.astype("<f8").tobytes()).hexdigest()
            for name, x in {"train": train, **paths}.items()
        },
        "training": diagnostics,
        "paths": results,
        "summary": summary,
        "dev10_worst_error_replay_difference": replay_error,
        "pass": replay_error <= GATES["replay_error_atol"]
        and all(r["pass"] for r in results.values()),
    }


def crosscheck_dev10(result, old):
    """Compare the same physical edges, requiring both directions with no broadcasting."""
    if not old["pass"] or old["physical_vectors_e_bohr"].keys() != result["paths"].keys():
        raise ValueError("expected matching dev10 paths")
    error = 0.0
    for name, path in result["paths"].items():
        if result["geometry_sha256"][name] != old["geometry_sha256"][name]:
            raise ValueError("dev10 geometry mismatch")
        measured = np.asarray(path["physical_vectors_e_bohr"])
        reference = np.asarray(old["physical_vectors_e_bohr"][name])
        if reference.shape != measured.shape or not np.isfinite(reference).all():
            raise ValueError("expected finite dev10 vectors in both directions")
        error = max(error, float(np.abs(measured - reference).max()))
    return error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", action="store_true", help="emit the compact test fixture")
    parser.add_argument("--check-dev10", type=Path, help="check every target against example 20")
    args = parser.parse_args()
    results = [run_benchmark(b) for b in ("sto-3g", "6-31g")]
    if args.check_dev10:
        previous = json.loads(args.check_dev10.read_text(encoding="utf-8"))
        if not previous["pass"] or previous["schema"] != "generaldia.h3plus-mixing.v1":
            raise ValueError("expected a successful full dev10 report")
        for r in results:
            old = next(x for x in previous["results"] if x["basis"] == r["basis"])
            error = crosscheck_dev10(r, old)
            r["all_links_error_vs_dev10_e_bohr"] = error
            r["pass"] &= error <= GATES["reference_atol_e_bohr"]
    passed = all(r["pass"] for r in results) and (
        results[0]["geometry_sha256"] == results[1]["geometry_sha256"]
    )
    files = [
        PREVIOUS,
        REPLAY,
        DEV10["CHECKPOINT"],
        Path(__file__),
        *[
            ROOT / "generaldia" / f"{name}.py"
            for name in (
                "h3plus_manifold",
                "h3plus_mixing",
                "h3plus_model",
                "h3plus_optics",
                "topology",
                "electronic_structure/h3plus_ci",
                "electronic_structure/h3plus_frames",
                "electronic_structure/singlet_oracle",
            )
        ],
    ]
    report = {
        "schema": "generaldia.h3plus-manifold.v1",
        "gates": GATES,
        "environment": {
            "python": platform.python_version(),
            **{k: version(k) for k in ("generaldia", "torch", "pyscf", "numpy")},
        },
        "source_sha256": {
            str(p.resolve().relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in files
        },
        "results": results,
        "pass": passed,
    }
    if args.summary and passed:
        report = {r["basis"]: r["summary"] for r in results}
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
