"""Four frozen LiH selections followed by regional validation on fresh lengths."""

import argparse
import json
import platform
import runpy
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np

import generaldia as gd
from generaldia.electronic_structure.determinant_overlaps import DeterminantColumnReader

HERE = Path(__file__).resolve().parent
F = runpy.run_path(str(HERE / "lih_regional_fit.py"))
P, D, R = F["P"], F["D"], F["R"]
LIMIT = F["LIMIT"]


def hashes():
    return {
        **P["hashes"](),
        f"examples/{Path(__file__).name}": sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def freeze(bases, archive=None):
    rows, contexts, arrays = {}, {}, {}
    for basis in bases:
        s, contexts[basis] = F["choose"](basis)
        rows[basis] = {"selection": s}
        if archive is not None:
            arrays.update(F["export_arrays"](basis, s, contexts[basis]))
    if archive is not None:
        np.savez_compressed(archive, **arrays)
    return {
        "version": gd.__version__,
        "source_sha256": hashes(),
        "python": platform.python_version(),
        "packages": {k: version(k) for k in ("numpy", "scipy", "pyscf", "torch")},
        "train_limit": F["TRAIN_LIMIT"],
        "limit": LIMIT,
        "step": F["H"],
        "score_centers": R["score_centers"]().tolist(),
        "results": rows,
    }, contexts


def grid_predictions(context, selection, r):
    """Predict every matched control before generating any physical labels."""
    train, frames, contexts = context
    reader = DeterminantColumnReader(frames, 4)
    design = gd.acquire_frame_landmarks(
        P["chart"](train, 5)[0],
        reader,
        anchors=(20,),
        cutoffs=(2, 4),
        min_landmarks=16,
        max_landmarks=16,
    )
    for arm in selection["arms"].values():
        if arm["acquired"] != list(design.indices[: len(arm["acquired"])]):
            raise ValueError("non-nested acquisition")
    coeff = contexts["pooled_global"][2]
    c = P["states"](coeff, r)
    chosen = {
        name: F["predict"](fit, spec, P["states"](ham, r), r)
        for name, (fit, spec, ham, _) in contexts.items()
    }
    grid = []
    matched = set()
    for m in F["BUDGETS"]:
        ids = design.indices[:m]
        cols = design.columns[:, :m]
        for spec in F["GLOBAL"] + F["LOCAL"]:
            x = F["features"](train, spec)[0]
            fit = gd.fit_frame_transport(x, cols, ids, P["ANCHOR"])
            pred = F["predict"](fit, spec, c, r)
            for name, arm in selection["arms"].items():
                if len(arm["indices"]) == m and (arm["degree"], arm["intervals"]) == spec:
                    np.testing.assert_allclose(pred, chosen[name], atol=1e-13, rtol=1e-9)
                    matched.add(name)
            grid.append(
                {
                    "count": m,
                    **F["describe"](spec),
                    "cost": F["ledger"](ids, True)["total"],
                    "condition": float(np.linalg.cond(x)),
                    "residual": max(design.trace[m - 1].maxima),
                    "prediction": pred.tolist(),
                }
            )
    if matched != set(chosen):
        raise ValueError("missing control for a frozen choice")
    # Evaluating this proxy at the new sources is a post-selection diagnostic.
    proxy = F["proxy"](reader, (r - 1.35) / F["S"]).estimate
    if reader.pairs != F["ledger"](design.indices, True)["total"]:
        raise ValueError("unexpected measurement in control sweep")
    return {
        "order": list(design.indices),
        "control_pairs": reader.pairs,
        "grid": grid,
        "proxy": proxy.tolist(),
        "evaluation": {n: {"prediction": p.tolist()} for n, p in chosen.items()},
    }


def evaluate(row, groups):
    truth = np.mean(row["reference"]["directed"][0], axis=0)
    if not np.isfinite(truth).all() or truth.min() <= 0:
        raise ValueError("invalid reference loss")
    proxy = np.array(row["proxy"])
    row["proxy_pointwise_max"] = float(np.max(np.abs(proxy - truth) / truth))
    row["proxy_errors"] = [
        (abs(proxy[..., sl] - truth[..., sl]).sum(axis=-1) / truth[..., sl].sum(axis=-1)).tolist()
        for sl in groups.values()
    ]
    for cell in (*row["grid"], *row["evaluation"].values()):
        p = np.array(cell["prediction"])
        e = F["relative_errors"](p, truth, groups)
        cell.update(
            errors=e.tolist(),
            worst=float(e.max()),
            pointwise_max=float(np.max(np.abs(p - truth) / truth)),
        )
    for name, cell in row["evaluation"].items():
        cell["passed"] = row["selection"]["arms"][name]["satisfied"] and cell["worst"] < LIMIT
    rec = row["selection"]["recommended"]
    row["passed"] = rec is not None and row["evaluation"][rec]["passed"]


def run(*, select_only=False, archive=None, bases=D["BASES"]):
    report, contexts = freeze(bases, archive)
    if select_only:
        return report
    r, targets, groups = R["probes"]()
    report.update(sources=r.tolist(), targets=targets[0].tolist(), regions=list(groups))
    for basis, row in report["results"].items():
        row.update(grid_predictions(contexts[basis], row["selection"], r))
    for basis, row in report["results"].items():
        frames = contexts[basis][1]
        delta = [D["CHECKS"]["spin_check"](frames[i]) for i in (0, 20, 40)]
        if not np.isfinite(delta).all() or max(delta) > 1e-9:
            raise ValueError("mixed-spin spectrum disagreement")
        row["mixed_spin_max_abs_hartree"] = max(delta)
        row["reference"] = P["physical"](basis, r, targets)
        evaluate(row, groups)
    report["passed"] = all(row["passed"] for row in report["results"].values())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--select-only", action="store_true", help="stop before controls and reference calculations"
    )
    parser.add_argument(
        "--archive", type=Path, help="write all frozen models and measured overlaps as NPZ"
    )
    print(json.dumps(run(**vars(parser.parse_args())), allow_nan=False))
