"""Training-only LiH degree and acquisition choices, then a separate budget sweep."""

from __future__ import annotations

import argparse
import json
import platform
import runpy
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np

import generaldia as gd
from generaldia.electronic_structure.determinant_overlaps import (
    DeterminantColumnReader,
    determinant_overlap,
)

HERE = Path(__file__).resolve().parent
PRIOR = runpy.run_path(str(HERE / "28_lih_ablation.py"))
D = PRIOR["D"]
DEGREES = tuple(range(5, 16, 2))
BUDGETS = tuple(range(5, 17))
BLOCKS = ((0,), (2, 3))
STEPS = (0.006, 0.012)
TRAIN_LIMIT = 0.0004
LIMIT = 0.0005
ANCHOR = 20


def probe_lengths():
    """Use coordinates only. None of the old scans enter the new evaluation."""
    train, groups = D["split"]()
    earlier = PRIOR["probes"]()[1]
    r = 1.35 + 0.0125 * (2.735 + 1.5 * np.arange(24))
    targets = r + np.outer(STEPS, (-1, 1))[..., None]
    new = np.concatenate((r, targets.ravel()))
    old = np.concatenate((train, earlier.ravel(), *[g.ravel() for g in groups.values()]))
    if (
        len(np.unique(np.r_[old, new].round(9))) != 365
        or new.min() <= train.min()
        or new.max() >= train.max()
    ):
        raise ValueError("repeat or out-of-domain LiH probe")
    return r, targets


def chart(r, degree):
    return gd.chebyshev_features(r, center=1.60, scale=0.25, degree=degree)


def hamiltonian(train, energies, column):
    u, _, vt = np.linalg.svd(column.swapaxes(1, 2))
    q = u @ vt
    h = (q * energies[:, None, :4]) @ q.swapaxes(1, 2)
    return np.linalg.lstsq(D["chart"](train)[0], h.reshape(len(train), -1), rcond=None)[0]


def states(coeff, r):
    h = (D["chart"](r)[0] @ coeff).reshape(-1, 4, 4)
    e, c = np.linalg.eigh((h + h.swapaxes(1, 2)) / 2)
    if np.diff(e, axis=1)[:, :2].min() <= 1e-3:
        raise ValueError("unresolved predicted block")
    return c


def predict(model, degree, c, r, steps):
    """Return (steps, derivative/finite, ground/pair, center) symmetric losses."""
    steps = np.asarray(steps)
    x, dx = chart(r, degree)
    origin = model.frames(x)
    shifted = r + np.outer(steps, (-1, 1))[..., None]
    target = model.frames(chart(shifted.ravel(), degree)[0]).reshape(len(steps), 2, *origin.shape)
    rows = []
    for block in BLOCKS:
        vectors = c[:, :, block]
        psi = origin @ vectors
        residual = psi - target @ (target.swapaxes(-1, -2) @ psi)
        finite = np.mean(np.sum(residual**2, axis=-2), axis=(1, 3))
        rate = model.subspace_loss_rate(x, dx, vectors)
        rows.append(np.stack([steps[:, None] ** 2 * rate, finite], axis=1))
    return np.stack(rows, axis=2)


def errors(predicted, reference):
    """Relative L1 errors retaining separate estimator and source axes."""
    p, y = map(np.asarray, (predicted, reference))
    if (
        p.shape != (*y.shape[:-2], 2, *y.shape[-2:])
        or not np.isfinite(p).all()
        or not np.isfinite(y).all()
        or np.min(y) < 0
        or np.min(y.sum(axis=-1)) <= 0
    ):
        raise ValueError("invalid model or reference losses")
    return abs(p - np.expand_dims(y, -3)).sum(axis=-1) / np.expand_dims(y.sum(axis=-1), -2)


def stencil_pairs(n):
    return {
        (i, i + d) for d in (1, 2) for i in range(n - d) if 2 <= i < n - 2 or 2 <= i + d < n - 2
    }


def cost(ids, n):
    measured = {(i, j) for i in range(n) for j in range(i + 1, n) if i in ids or j in ids}
    union = measured | stencil_pairs(n)
    return {"columns": len(measured), "additional": len(union) - len(measured), "total": len(union)}


def select(basis):
    """No reference energies or overlap labels outside the 41 training geometries."""
    train = D["split"]()[0]
    frames = D["solve"](basis, train)
    spectrum = D["spectrum"](frames)
    reader = DeterminantColumnReader(frames, 4)
    stencil = gd.training_loss_stencil(
        reader.pair, len(train), spacing=0.0125, step=STEPS[0], blocks=BLOCKS
    )
    if reader.pairs != len(stencil_pairs(len(train))):
        raise ValueError("incorrect training stencil cost")
    coeff = hamiltonian(train, np.array(spectrum["energies_hartree"]), reader(ANCHOR))
    centers = train[2:-2]
    c = states(coeff, centers)
    designs = {d: chart(train, d)[0] for d in DEGREES}
    measured = []

    def score(degree, model):
        losses = predict(model, degree, c, centers, STEPS[:1])[0]
        measured.append(losses.tolist())
        return float(errors(losses, stencil.estimate).max())

    selected = gd.select_frame_complexity(
        designs,
        reader,
        score,
        anchor_index=ANCHOR,
        cutoffs=(2, 4),
        min_landmarks=BUDGETS[0],
        max_landmarks=BUDGETS[-1],
        target=TRAIN_LIMIT,
    )
    bill = cost(selected.acquired, len(train))
    if reader.indices != selected.acquired or reader.pairs != bill["total"]:
        raise ValueError("training reads differ from declared cost")
    result = {
        "spectrum": spectrum,
        "indices": list(selected.indices),
        "acquired": list(selected.acquired),
        "degree": selected.degree,
        "cost": bill,
        "satisfied": selected.satisfied,
        "stencil": {key: v.tolist() for key, v in asdict(stencil).items()},
        "trials": [
            {**asdict(row), "losses": values}
            for row, values in zip(selected.trials, measured, strict=True)
        ],
        "design_condition": {str(d): float(np.linalg.cond(x)) for d, x in designs.items()},
    }
    return result, (train, reader, coeff, selected.model)


def sweep(selection, context, r):
    """Run all comparisons after both decisions. No further decisions are made."""
    train, reader, coeff, model = context
    probe_states = states(coeff, r)
    training_states = states(coeff, train[2:-2])
    reference = np.array(selection["stencil"]["estimate"])
    design = gd.acquire_frame_landmarks(
        D["chart"](train)[0],
        reader,
        anchors=(ANCHOR,),
        cutoffs=(2, 4),
        min_landmarks=BUDGETS[-1],
        max_landmarks=BUDGETS[-1],
    )
    ids = design.indices
    if list(ids[: len(selection["acquired"])]) != selection["acquired"]:
        raise ValueError("non-nested landmark order")
    rows = []
    for m in (*BUDGETS, len(train)):
        chosen = ids[:m] if m < len(train) else tuple(range(len(train)))
        cols = np.stack([reader(i) for i in chosen], axis=1)
        residual = max(design.trace[m - 1].maxima) if m < len(train) else None
        for degree in DEGREES:
            fit = gd.fit_frame_transport(chart(train, degree)[0], cols, chosen, ANCHOR)
            proxy = predict(fit, degree, training_states, train[2:-2], STEPS[:1])[0]
            test = predict(fit, degree, probe_states, r, STEPS)
            if m == len(selection["indices"]) and degree == selection["degree"]:
                frozen = predict(model, degree, probe_states, r, STEPS)
                if not np.allclose(test, frozen, atol=1e-13, rtol=1e-9):
                    raise ValueError("selected predictions changed in comparison run")
                test = frozen
            rows.append(
                {
                    "count": m,
                    "degree": degree,
                    "rank": fit.coefficients.shape[1],
                    "cost": cost(chosen, len(train)),
                    "residual": residual,
                    "training_score": float(errors(proxy, reference).max()),
                    "prediction": test.tolist(),
                }
            )
    if reader.pairs != len(train) * (len(train) - 1) // 2:
        raise ValueError("incomplete dense comparison")
    return {"order": list(ids), "grid": rows}


def physical(basis, r, targets):
    frames = D["solve"](basis, np.r_[r, targets.ravel()])
    spectrum = D["spectrum"](frames)
    n = len(r)
    blocks = []
    worst = 0.0
    for i, neighbor in enumerate(frames[n:]):
        source = frames[i % n]
        block = determinant_overlap(source, neighbor)[:4, :4]
        other = D["CHECKS"]["cross_check"](source, neighbor)
        if not np.allclose(block, other, atol=1e-9, rtol=0):
            raise ValueError("determinant contraction disagreement")
        worst = max(worst, float(abs(block - other).max()))
        blocks.append(block)
    signed = D["losses"](np.array(blocks).reshape(len(targets), 2, n, 4, 4))
    loss = np.stack([signed["ground_4"], signed["pair_4"]], axis=2)
    return {"spectrum": spectrum, "directed": loss.tolist(), "overlap_max_abs": worst}


def evaluate(row):
    truth = np.mean(row["reference"]["directed"], axis=1)
    choice = row["selection"]
    first = None
    for cell in row["grid"]:
        metric = errors(cell["prediction"], truth)
        cell["errors"] = metric.tolist()
        cell["worst"] = metric.max(axis=(1, 2)).tolist()
        if first is None and cell["worst"][0] < LIMIT:
            first = [cell["count"], cell["degree"]]
        if cell["count"] == len(choice["indices"]) and cell["degree"] == choice["degree"]:
            row["selected_worst"] = cell["worst"]
    row["retrospective_first"] = first


def hashes():
    root = Path(gd.__file__).resolve().parent
    paths = {p.relative_to(root.parent).as_posix(): p for p in root.rglob("*.py")}
    for pattern in ("27_*.py", "28_*.py", "29_*.py", "lih_*.py"):
        paths.update({f"examples/{p.name}": p for p in HERE.glob(pattern)})
    return {key: sha256(p.read_bytes()).hexdigest() for key, p in sorted(paths.items())}


def run(*, select_only=False, bases=D["BASES"]):
    rows, contexts = {}, {}
    for b in bases:
        selection, contexts[b] = select(b)
        rows[b] = {"selection": selection}
    report = {
        "version": gd.__version__,
        "source_sha256": hashes(),
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("pyscf", "numpy", "scipy", "torch")},
        "train_limit": TRAIN_LIMIT,
        "limit": LIMIT,
        "steps": STEPS,
        "degrees": DEGREES,
        "budgets": BUDGETS,
        "results": rows,
    }
    if select_only:
        return report
    r, targets = probe_lengths()
    report.update(sources=r.tolist(), targets=targets.tolist())
    for b, row in rows.items():
        row.update(sweep(row["selection"], contexts[b], r))
    for b, row in rows.items():
        row["reference"] = physical(b, r, targets)
        evaluate(row)
    report["passed"] = all(
        row["selection"]["satisfied"] and row["selected_worst"][0] < LIMIT for row in rows.values()
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--select-only",
        action="store_true",
        help="read only the training data through the stopping decision",
    )
    print(json.dumps(run(**vars(parser.parse_args())), indent=2, allow_nan=False))
