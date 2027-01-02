"""Check the two LiH reports and run the supplemental frozen boundary probes."""

import argparse
import json
import runpy
from pathlib import Path

import numpy as np

D = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/29_lih_adaptive.py"))


def check_reports(selection, report):
    """Compare decisions across runs and reconstruct the primary result from losses."""
    if (
        report["source_sha256"] != D["hashes"]()
        or selection["source_sha256"] != report["source_sha256"]
        or report["steps"] != list(D["STEPS"])
        or not report["passed"]
    ):
        raise ValueError("different source, unexpected steps or failed primary benchmark")
    for basis in D["D"]["BASES"]:
        row = report["results"][basis]
        a = selection["results"][basis]["selection"]
        b = row["selection"]
        if (
            not a["satisfied"]
            or not b["satisfied"]
            or any(a[k] != b[k] for k in ("indices", "degree", "acquired", "cost"))
        ):
            raise ValueError("inconsistent LiH selections")
        selected, first = row["selected_worst"], row["retrospective_first"]
        D["evaluate"](row)
        np.testing.assert_allclose(selected, row["selected_worst"], rtol=1e-9, atol=1e-13)
        if first != row["retrospective_first"] or row["selected_worst"][0] >= D["LIMIT"]:
            raise ValueError("failed held-out comparison")


def boundary_check(report):
    """Rebuild the fixed choices without reselecting or trying alternative models."""
    train, groups = D["D"]["split"]()
    r0, t0 = D["probe_lengths"]()
    old = np.concatenate(
        (
            train,
            *(g.ravel() for g in groups.values()),
            D["PRIOR"]["probes"]()[1].ravel(),
            r0,
            t0.ravel(),
        )
    )
    offsets = np.array([0.555, 1.085, 1.615, 2.145])
    r = 1.35 + 0.0125 * np.r_[offsets, 40 - offsets[::-1]]
    h = D["STEPS"][0]
    targets = r + np.array([[[-h], [h]]])
    if (
        len(np.unique(np.r_[old, r, targets.ravel()].round(9))) != 389
        or targets.min() <= train[0]
        or targets.max() >= train[-1]
    ):
        raise ValueError("repeat or out-of-domain boundary probe")
    out = {"sources": r.tolist(), "step": h, "results": {}}
    for basis in D["D"]["BASES"]:
        selection = report["results"][basis]["selection"]
        ids, degree = selection["indices"], selection["degree"]
        frames = D["D"]["solve"](basis, train)
        energies = np.array(D["D"]["spectrum"](frames)["energies_hartree"])
        np.testing.assert_allclose(
            energies, selection["spectrum"]["energies_hartree"], rtol=0, atol=1e-9
        )
        checks = [D["D"]["CHECKS"]["spin_check"](frames[i]) for i in (0, 20, 40)]
        if not np.isfinite(checks).all() or max(checks) > 1e-9:
            raise ValueError("mixed-spin check failed")
        reader = D["DeterminantColumnReader"](frames, 4)
        cols = np.stack([reader(i) for i in ids], axis=1)
        fit = D["gd"].fit_frame_transport(D["chart"](train, degree)[0], cols, ids, D["ANCHOR"])
        ham = D["hamiltonian"](train, energies, reader(D["ANCHOR"]))
        prediction = D["predict"](fit, degree, D["states"](ham, r), r, [h])[0]
        ref = D["physical"](basis, r, targets)
        truth = np.mean(ref["directed"][0], axis=0)
        errors = {
            key: D["errors"](prediction[..., sl], truth[..., sl]).tolist()
            for key, sl in (("left", slice(4)), ("right", slice(4, None)), ("pooled", slice(None)))
        }
        out["results"][basis] = {
            **ref,
            "mixed_spin_max_abs_hartree": max(checks),
            "directed": ref["directed"][0],
            "prediction": prediction.tolist(),
            "errors": errors,
            "individual": (abs(prediction - truth) / truth).tolist(),
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    primary = json.loads(args.report.read_text(encoding="utf-8"))
    check_reports(json.loads(args.selection.read_text(encoding="utf-8")), primary)
    print(json.dumps(boundary_check(primary), indent=2, allow_nan=False))
