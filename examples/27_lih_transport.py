"""Four-electron LiH overlap transport, with separate calibration and test stretches."""

from __future__ import annotations

import argparse
import json
import platform
import runpy
from dataclasses import asdict, replace
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np

import generaldia as gd
from generaldia.electronic_structure.determinant_frames import determinant_frame
from generaldia.electronic_structure.determinant_overlaps import (
    DeterminantColumnReader,
    determinant_overlap,
)

HERE = Path(__file__).resolve().parent
CHECKS = runpy.run_path(str(HERE / "lih_checks.py"))
CAL = runpy.run_path(str(HERE / "lih_calibration.py"))
STEPS = np.array([0.012, 0.006, 0.003])
BASES = ("sto-3g", "6-31g")
AXIS = np.array([[0, 0, -0.5], [0, 0, 0.5]])
# Retained size and source columns in ascending energy order.
CHANNELS = {"ground_2": (2, slice(0, 1)), "ground_4": (4, slice(0, 1)), "pair_4": (4, slice(2, 4))}


def split():
    """Keep all training, calibration and test bond lengths distinct."""
    train = 1.35 + 0.0125 * np.arange(41)
    j = np.arange(12)
    groups = {}
    for name, offset in (("calibration", j % 2), ("test", 1 - j % 2)):
        source = 1.35 + 0.0125 * (2.36 + 3 * j + offset)
        targets = source + np.outer(STEPS, [-1, 1])[..., None]
        groups[name] = np.concatenate((source[None], targets.reshape(-1, len(j))))
    all_r = np.concatenate((train, *[g.ravel() for g in groups.values()]))
    if (
        len(np.unique(all_r.round(9))) != len(all_r)
        or all_r.min() < train[0]
        or all_r.max() > train[-1]
    ):
        raise ValueError("duplicate or out-of-domain lengths")
    return train, groups


def chart(r):
    xyz = r[:, None, None] * AXIS
    return gd.diatomic_features(xyz, np.broadcast_to(AXIS, xyz.shape), center=1.60, scale=0.25)


def spectrum(frames):
    energies = np.stack([f.energies for f in frames])
    gaps = np.diff(energies, axis=1)
    spin = float(np.max(np.abs([f.spin_square for f in frames])))
    residual = float(np.max([f.residuals for f in frames]))
    if (
        gaps.shape[1] != 4
        or not np.isfinite(gaps).all()
        or gaps[:, [0, 1, 3]].min() <= 1e-3
        or abs(gaps[:, 2]).max() >= 1e-7
        or not spin < 1e-7
        or not residual <= 1e-7
    ):
        raise ValueError("unresolved LiH levels or invalid singlet calculation")
    return {
        "energies_hartree": energies.tolist(),
        "spin_max": spin,
        "residual_max_hartree": residual,
    }


def solve(basis, lengths):
    return [determinant_frame((3, 1), r * AXIS, basis, charge=0, n_states=5) for r in lengths]


def train_models(basis, train, check):
    """Share columns between K=2 and K=4 and both prefixes in a single basis."""
    frames = solve(basis, train)
    record = spectrum(frames)
    record["orbitals"] = frames[0].mo.shape[1]
    if check:
        delta = [CHECKS["spin_check"](frames[i]) for i in (0, 20, 40)]
        if not np.isfinite(delta).all() or max(delta) > 1e-9:
            raise ValueError("mixed-spin spectrum disagreement")
        record["mixed_spin_max_abs_hartree"] = delta
    x = chart(train)[0]
    reader = DeterminantColumnReader(frames, n_states=4)
    design = gd.acquire_frame_landmarks(x, reader, anchors=(20,), cutoffs=(2, 4))
    ids = design.indices
    if (
        not design.satisfied
        or reader.indices != ids
        or reader.pairs != design.trace[-1].pairs
        or len(ids) < 2
    ):
        raise ValueError("incomplete acquisition or invalid pair count")
    record.update(indices=list(ids), pairs=reader.pairs, trace=[asdict(t) for t in design.trace])
    fits = {}
    for k in (2, 4):
        columns = design.columns[:, :, :k, :k]
        final = gd.fit_frame_transport(x, columns, ids, 20)
        prior = gd.fit_frame_transport(x, columns[:, :-1], ids[:-1], 20)
        # The measured anchor column is shared by both prefixes.
        u, _, vt = np.linalg.svd(columns[:, 0].swapaxes(1, 2))
        q = u @ vt
        energies = np.array(record["energies_hartree"])[:, :k]
        h = (q * energies[:, None, :]) @ q.swapaxes(1, 2)
        coeff = np.linalg.lstsq(x, h.reshape(len(x), -1), rcond=None)[0]
        fits[k] = (final, prior, coeff)
        record[f"K{k}"] = {
            "rank": final.coefficients.shape[1],
            "anchor_min": final.minimum_anchor_singular,
            "condition": final.retained_condition,
        }
    return record, fits


def predict(fits, lengths):
    """Predict signed finite losses and normal derivatives from the fit only."""
    x, dx = chart(lengths[0])
    xt = chart(lengths[1:].ravel())[0]
    result = {}
    for k, (model, prev, coeff) in fits.items():
        h = (x @ coeff).reshape(-1, k, k)
        e, states = np.linalg.eigh((h + h.swapaxes(1, 2)) / 2)
        if np.diff(e, axis=1)[:, : min(k - 1, 2)].min() <= 1e-3:
            raise ValueError("predicted source block is unresolved")
        origin = model.frames(x)
        target = model.frames(xt).reshape(len(STEPS), 2, *origin.shape)
        for label, (size, block) in CHANNELS.items():
            if size != k:
                continue
            c = states[:, :, block]
            psi = origin @ c
            normal = psi - target @ (target.swapaxes(-1, -2) @ psi)
            result[label] = {
                "rate": model.subspace_loss_rate(x, dx, c).tolist(),
                "previous_rate": prev.subspace_loss_rate(x, dx, c).tolist(),
                "loss": (np.sum(normal**2, axis=(-2, -1)) / c.shape[-1]).tolist(),
            }
    return result


def lithium_fixed(frame):
    """Translate the entire AO basis at this geometry so that Li stays at zero."""
    xyz = frame.mol.atom_coords()
    translated = frame.mol.set_geom_(xyz - xyz[0], unit="Bohr", inplace=False)
    return replace(frame, mol=translated)


def losses(blocks):
    """Per-state mean over the source block, with projection onto all K targets."""
    result = {}
    for label, (k, block) in CHANNELS.items():
        loss = 1 - np.mean(np.sum(blocks[..., block, :k] ** 2, axis=-1), axis=-1)
        if not np.isfinite(loss).all() or loss.min() < -1e-10:
            raise ValueError("invalid reference projection loss")
        result[label] = np.maximum(loss, 0).tolist()
    return result


def reference(basis, lengths, check, translated):
    frames = solve(basis, lengths.ravel())
    record = spectrum(frames)
    n = lengths.shape[1]

    def links(batch, overlap):
        pairs = [overlap(batch[i % n], f)[:4, :4] for i, f in enumerate(batch[n:])]
        return np.array(pairs).reshape(len(STEPS), 2, n, 4, 4)

    physical = links(frames, determinant_overlap)
    record["loss"] = losses(physical)
    # Avoid cancellation between nearly identical two- and four-state losses.
    record["extra_ground_capture"] = np.sum(physical[..., 0, 2:4] ** 2, axis=-1).tolist()
    if check:
        delta = float(abs(physical - links(frames, CHECKS["cross_check"])).max())
        if not np.isfinite(delta) or delta > 1e-9:
            raise ValueError("orbital transformation disagrees with determinant minors")
        record["overlap_max_abs"] = delta
    if translated:
        moved = [lithium_fixed(f) for f in frames]
        record["li_fixed_loss"] = losses(links(moved, determinant_overlap))
    return record


def warning(pred, target):
    h2 = STEPS[1] ** 2
    disagreement = h2 * abs(np.array(pred["rate"]) - pred["previous_rate"])
    error = abs(np.mean(pred["loss"][1], axis=0) - np.mean(target[1], axis=0))
    return disagreement, error


def assess(pred, target, fixed, calibration):
    h2 = STEPS[:, None] ** 2
    approx = h2 * np.asarray(pred["rate"])
    physical = np.mean(target, axis=1)
    model = np.mean(pred["loss"], axis=1)

    def relative(a, b):
        return (abs(a - b).sum(axis=1) / b.sum(axis=1)).tolist()

    refinement = relative(approx, model)
    if not np.all(np.diff(refinement) < 0):
        raise ValueError("derivative failed step refinement against fitted frames")
    return {
        "derivative_to_fit": refinement,
        "derivative_to_physical": relative(approx, physical),
        "fit_to_physical": relative(model, physical),
        "mae": abs(model - physical).mean(axis=1).tolist(),
        "li_fixed_over_midpoint": (np.mean(fixed, axis=(1, 2)) / physical.mean(axis=1)).tolist(),
        "warning": CAL["score"](calibration, *warning(pred, target)),
    }


def hashes():
    root = Path(gd.__file__).resolve().parent
    files = {p.relative_to(root.parent).as_posix(): p for p in root.rglob("*.py")}
    files.update({f"examples/{p.name}": p for p in (Path(__file__), *HERE.glob("lih_*.py"))})
    return {key: sha256(p.read_bytes()).hexdigest() for key, p in sorted(files.items())}


def run(*, check=False, predict_only=False, bases=BASES):
    train, groups = split()
    rows = {}
    for basis in bases:
        training, fits = train_models(basis, train, check)
        rows[basis] = {
            "training": training,
            "predictions": {name: predict(fits, x) for name, x in groups.items()},
        }
    report = {
        "version": gd.__version__,
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("numpy", "scipy", "pyscf", "torch")},
        "source_sha256": hashes(),
        "train_angstrom": train.tolist(),
        "steps_angstrom": STEPS.tolist(),
        "lengths_angstrom": {name: r.tolist() for name, r in groups.items()},
        "results": rows,
    }
    if predict_only:
        return report
    for basis, row in rows.items():
        ref = reference(basis, groups["calibration"], check, False)
        row["calibration"] = ref
        row["scales"] = {
            label: CAL["calibrate"](*warning(pred, ref["loss"][label]))
            for label, pred in row["predictions"]["calibration"].items()
        }
    for basis, row in rows.items():
        ref = reference(basis, groups["test"], check, True)
        row["test"] = ref
        row["metrics"] = {
            label: assess(
                pred, ref["loss"][label], ref["li_fixed_loss"][label], row["scales"][label]
            )
            for label, pred in row["predictions"]["test"].items()
        }
        row["extra_ground_capture_max"] = float(np.max(ref["extra_ground_capture"]))
    metrics = [m for row in rows.values() for m in row["metrics"].values()]
    report["passes_loss_target"] = all(max(m["derivative_to_physical"]) < 0.0005 for m in metrics)
    report["passes_warning_screen"] = all(m["warning"]["passes"] for m in metrics)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="add mixed-spin and overlap cross-checks"
    )
    parser.add_argument("--predict-only", action="store_true", help="compute no probe references")
    args = parser.parse_args()
    print(json.dumps(run(**vars(args)), indent=2, allow_nan=False))
