"""Test a local geometric loss estimator on independently fitted singlet systems."""

from __future__ import annotations

import argparse
import json
import platform
import runpy
from dataclasses import asdict
from functools import partial
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np

import generaldia as gd
from generaldia.electronic_structure.fci_dipoles import FCIDipoleBackend
from generaldia.electronic_structure.h3plus_frames import frame_overlap, two_electron_frame
from generaldia.electronic_structure.h3plus_gram import SingletColumnReader

HERE = Path(__file__).resolve().parent
PROBES = runpy.run_path(str(HERE / "transport_probes.py"))
STEPS = PROBES["STEPS"]
# Ordered nuclei, charge, nested singlet cutoffs, reference index.
SYSTEMS = {
    "H3+": ((1, 1, 1), 1, (3, 6), 1),
    "H2": ((1, 1), 0, (2,), 20),
    "HeH+": ((2, 1), 1, (2,), 20),
}
BASES = ("sto-3g", "6-31g")


def isolation(energies, cutoffs):
    """Require only ground and external gaps. Internal degeneracies are allowed."""
    gaps = np.diff(energies, axis=1)
    if (
        not np.isfinite(gaps).all()
        or gaps.min() < -1e-12
        or gaps.shape[1] + 1 < max(cutoffs, default=1)
    ):
        raise ValueError("invalid ordered spectrum")
    result = {}
    for k in (1, *cutoffs):
        if k <= gaps.shape[1]:
            result[str(k)] = float(gaps[:, k - 1].min())
            if result[str(k)] <= 1e-3:
                raise ValueError(f"unresolved singlet boundary {k}")
    return result


def source_states(x, x0, column, energies):
    """Fit the anchor Hamiltonian once for both landmark prefixes."""
    n, k, _ = column.shape
    u, _, vt = np.linalg.svd(column.swapaxes(1, 2))
    q = u @ vt
    h = (q * energies[:, None, :k]) @ q.swapaxes(1, 2)
    coeff = np.linalg.lstsq(x, h.reshape(n, -1), rcond=None)[0]
    h0 = (x0 @ coeff).reshape(-1, k, k)
    e, states = np.linalg.eigh((h0 + h0.swapaxes(1, 2)) / 2)
    return states[:, :, 0], isolation(e, ())["1"]


def forecast(model, x0, dx, c, xt):
    """Compute rates at sources and direct projections to the two displaced frames."""
    psi = model.frames(x0) @ c[:, :, None]
    frames = model.frames(xt).reshape(len(STEPS), 2, len(c), *model.coefficients.shape[1:])
    residual = psi - frames @ (frames.swapaxes(-1, -2) @ psi)
    return {
        "rate_per_angstrom2": model.loss_rate(x0, dx, c).tolist(),
        "loss": np.sum(residual**2, axis=(-2, -1)).tolist(),
        "rank": model.coefficients.shape[1],
        "anchor_min": model.minimum_anchor_singular,
        "condition": model.retained_condition,
    }


def predict(name, basis, split):
    """Only the training frames require electronic calculations in this stage."""
    numbers, charge, cutoffs, anchor = SYSTEMS[name]
    train, source, velocity, targets = split
    if name == "H3+":
        chart = gd.triangle_features
        options = dict(
            anchors=(0, 1, 2), coverage=partial(gd.distortion_ratio, train), minimum_coverage=0.15
        )
    else:
        chart = partial(gd.diatomic_features, center=PROBES["CENTERS"][name], scale=0.15)
        options = dict(anchors=(anchor,))
    x = chart(train, np.zeros_like(train))[0]
    x0, dx = chart(source, velocity)
    flat = targets.reshape(-1, len(numbers), 3)
    xt = chart(flat, np.zeros_like(flat))[0]
    frames = [two_electron_frame(numbers, r, basis, charge=charge) for r in train]
    energies = np.stack([f.energies for f in frames])
    gaps = isolation(energies, cutoffs)
    reader = SingletColumnReader(frames, max(cutoffs))
    design = gd.acquire_frame_landmarks(x, reader, cutoffs=cutoffs, **options)
    ids = design.indices
    if (
        not design.satisfied
        or reader.indices != ids
        or reader.pairs != design.trace[-1].pairs
        or anchor not in ids[:-1]
    ):
        raise ValueError("incomplete acquisition or missing comparison prefix")
    fits = {}
    for k in cutoffs:
        columns = design.columns[:, :, :k, :k]
        c, gap = source_states(x, x0, columns[:, ids.index(anchor)], energies)
        final = gd.fit_frame_transport(x, columns, ids, anchor)
        previous = gd.fit_frame_transport(x, columns[:, :-1], ids[:-1], anchor)
        fits[str(k)] = {
            "predicted_ground_gap_hartree": gap,
            "final": forecast(final, x0, dx, c, xt),
            "previous": forecast(previous, x0, dx, c, xt),
        }
    return {
        "molecule": name,
        "basis": basis,
        "train_count": len(train),
        "training_gaps_hartree": gaps,
        "indices": list(ids),
        "pairs": reader.pairs,
        "trace": [asdict(s) for s in design.trace],
        "fits": fits,
    }


def reference(name, basis, split, check_fci):
    """Compute physical overlaps only after the models and scores are frozen."""
    numbers, charge, cutoffs, _ = SYSTEMS[name]
    _, source, _, targets = split
    solve = partial(two_electron_frame, numbers, basis=basis, charge=charge)
    starts = [solve(r) for r in source]
    energies = [f.energies for f in starts]
    blocks = []
    for pair in targets:
        for side in pair:
            for f, r in zip(starts, side, strict=True):
                other = solve(r)
                energies.append(other.energies)
                blocks.append(frame_overlap(f, other)[0, : max(cutoffs)])
    truth = np.array(blocks).reshape(len(STEPS), 2, len(source), -1)
    gaps = isolation(energies, cutoffs)
    other_rows = []
    if check_fci:
        backend = FCIDipoleBackend(
            basis=basis, charge=charge, n_states=max(cutoffs), conv_tol=1e-11
        )
        # Consecutive triples (minus, source, plus). Reverse the first link
        # and discard links between triples. All selected bras are at sources.
        for minus, plus in targets:
            xyz = np.stack((minus, source, plus), axis=1).reshape(-1, len(numbers), 3)
            path = backend.calculate_path(numbers, xyz, path_id=name)
            s = path.adjacent_overlaps.numpy()
            other_rows.append([s[0::3, :, 0], s[1::3, 0, :]])
    return gaps, truth, np.asarray(other_rows) if check_fci else None


def physical_loss(rows, k):
    loss = 1 - np.sum(rows[..., :k] ** 2, axis=-1)
    if not np.isfinite(loss).all() or loss.min() < -1e-10:
        raise ValueError("invalid physical projection loss")
    return np.maximum(loss, 0)


def relative(predicted, observed):
    norm = observed.sum()
    if norm <= 0:
        raise ValueError("zero reference scale")
    return float(np.abs(predicted - observed).sum() / norm)


def diagnostics(score, error):
    from scipy.stats import spearmanr

    def top3(v):
        return set(np.argsort(-v, kind="stable")[:3])

    rho = None
    if np.ptp(score) and np.ptp(error):
        rho = float(spearmanr(score, error).statistic)
    return {
        "spearman": rho,
        "recall_at_3": len(top3(score) & top3(error)) / 3,
        "relative_l1": relative(score, error),
    }


def evaluate(fit, truth, fci):
    if fci is not None:
        delta = float(np.max(np.abs(truth - fci)))
        if not np.isfinite(delta) or delta > 1e-9:
            raise ValueError("independent FCI projection disagreement")
        fit["fci_max_abs"] = delta
        fit["fci_loss"] = fci.tolist()
    fit["physical_loss"] = truth.tolist()
    metrics = []
    for i, h in enumerate(STEPS):
        pred, prev = (np.mean(m["loss"][i], axis=0) for m in (fit["final"], fit["previous"]))
        g, old = (np.asarray(m["rate_per_angstrom2"]) for m in (fit["final"], fit["previous"]))
        physical = truth[i].mean(axis=0)
        error = abs(pred - physical)
        metrics.append(
            {
                "h_angstrom": h,
                "derivative_to_fit": relative(h * h * g, pred),
                "derivative_to_physical": relative(h * h * g, physical),
                "fit_to_physical": relative(pred, physical),
                "loss_mae": float(error.mean()),
                "derivative_score": diagnostics(h * h * abs(g - old), error),
                "finite_score": diagnostics(abs(pred - prev), error),
            }
        )
    if not np.all(np.diff([m["derivative_to_fit"] for m in metrics]) < 0):
        raise ValueError("analytic prediction failed step refinement")
    fit["metrics"] = metrics


def hashes():
    package = Path(gd.__file__).resolve().parent
    files = {p.relative_to(package.parent).as_posix(): p for p in package.rglob("*.py")}
    files.update({f"examples/{p.name}": p for p in HERE.glob("*.py")})
    return {key: sha256(p.read_bytes()).hexdigest() for key, p in sorted(files.items())}


def run(*, predict_only=False, check_fci=False):
    if predict_only and check_fci:
        raise ValueError("validation incompatible with prediction-only run")
    probes = {name: PROBES["split"](name) for name in SYSTEMS}
    rows = [predict(name, b, split) for name, split in probes.items() for b in BASES]
    report = {
        "version": gd.__version__,
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("numpy", "scipy", "pyscf", "torch")},
        "source_sha256": hashes(),
        "steps_angstrom": STEPS,
        "signs": [-1, 1],
        "probes": {
            name: {"source": src.tolist(), "velocity": v.tolist(), "targets": t.tolist()}
            for name, (_, src, v, t) in probes.items()
        },
        "results": rows,
    }
    if predict_only:
        return report
    for row in rows:
        name = row["molecule"]
        gaps, truth, fci = reference(name, row["basis"], probes[name], check_fci)
        row["test_gaps_hartree"] = gaps
        for k, fit in row["fits"].items():
            evaluate(
                fit,
                physical_loss(truth, int(k)),
                physical_loss(fci, int(k)) if fci is not None else None,
            )
    scores = [f["metrics"][1]["derivative_score"] for r in rows for f in r["fits"].values()]
    report["passes_error_screen"] = all(
        s["spearman"] is not None and s["spearman"] > 0 and s["relative_l1"] < 1 for s in scores
    )
    return report


def compact(rows):
    return {
        f"{r['molecule']}/{r['basis']}/{k}": {
            "indices": r["indices"],
            "pairs": r["pairs"],
            "relative": [m["derivative_to_fit"] for m in f["metrics"]],
            "mae": [m["loss_mae"] for m in f["metrics"]],
            "mid": f["metrics"][1]["derivative_score"],
        }
        for r in rows
        for k, f in r["fits"].items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--predict-only", action="store_true")
    mode.add_argument("--check-fci", action="store_true")
    mode.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    report = run(predict_only=args.predict_only, check_fci=args.check_fci)
    print(
        json.dumps(
            compact(report["results"]) if args.summary else report, indent=2, allow_nan=False
        )
    )
