"""Audit all saved traces or a replay, including endpoint wavefunctions if available."""

import argparse
import json
from pathlib import Path

import numpy as np
from run import CASES, DT, HERE, Z

BASE = HERE.parent / "36_beh2_asymmetry"


def load(path):
    return np.genfromtxt(path, names=True, delimiter=",", encoding="utf-8")


def check(folder, base, states):
    runs = {name: load(folder / f"{name}.csv") for name in CASES}
    audit = {}
    for case, t in runs.items():
        if t.shape != (101,) or not np.isfinite(t.tolist()).all():
            raise ValueError(f"{case} missing or nonfinite samples")
        np.testing.assert_allclose(t["time_fs"], np.arange(101) * DT, rtol=0, atol=1e-13)
        probs = np.array([t[f"p{j}"] for j in range(4)])
        np.testing.assert_allclose(probs.sum(axis=0), t["norm"], rtol=0, atol=1e-12)
        norm = max(abs(t["norm"] - 1))
        drift = max(abs(t["energy_eV"] - t["energy_eV"][0]))
        if (
            norm > 1e-9
            or drift > 1e-6
            or probs.min() < 0
            or t["edge"].max() > 1e-5
            or t["edge"].min() < 0
        ):
            raise ValueError(f"{case} failed conservation or boundary check")
        if t["metric_eV"].min() < -1e-10 or probs[:2, 0].sum() > 1e-14:
            raise ValueError(f"Check metric or launch in {case}")
        leak = t["p0"] + t["p1"]
        audit[case] = dict(
            momentum_au=t["momentum_au"][0],
            E_eV=t["energy_eV"][0],
            norm_error=norm,
            drift_eV=drift,
            max_edge=t["edge"].max(),
            p3_native=t["p3"][-1],
            lower_ranks_end=leak[-1],
            lower_ranks_max=leak.max(),
            peak_fs=t["time_fs"][leak.argmax()],
            initial_G_eV=t["metric_eV"][0],
            final_G_eV=t["metric_eV"][-1],
            final_difference_A=t["mean_difference_A"][-1],
        )
    for i, j in [("main", "matched"), ("coarse", "coarse_matched")]:
        np.testing.assert_allclose(audit[i]["E_eV"], audit[j]["E_eV"], rtol=0, atol=2e-11)
    old = load(base / "results" / "pair_main.csv")
    np.testing.assert_allclose(
        audit["equal_energy"]["E_eV"], old["energy_eV"][0], rtol=0, atol=2e-11
    )
    checks = dict(frozen_vs_dev24_trace=max(abs(old["p_upper"] - runs["frozen"]["p3"])))
    if checks["frozen_vs_dev24_trace"] > 1e-5:
        raise ValueError("Check reference alignment or scalar limit")
    for case in ("coarse_gauge", "coarse_mirror", "coarse_half", "half"):
        refcase = "main" if case == "half" else "coarse"
        labels = [
            "p0",
            "p1",
            "p2",
            "p3",
            "mean_u_A",
            "mean_v_A",
            "mean_a_A",
            "mean_difference_A",
            "energy_eV",
            "metric_eV",
            "edge",
        ]
        errors = {}
        for k in labels:
            sign = -1 if case == "coarse_mirror" and k in ("mean_a_A", "mean_difference_A") else 1
            errors[k] = max(abs(runs[refcase][k] - sign * runs[case][k]))
        if max(errors.values()) > (1.0e-6 if case.endswith("half") else 1.0e-9):
            raise ValueError(f"{case} disagrees with coarse control")
        checks[case] = errors
    if states:
        for case in CASES:
            with np.load(folder / f"endpoint_{case}.npz") as f:
                b = f["state"]
                np.testing.assert_allclose(
                    np.vdot(b, b), runs[case]["norm"][-1], rtol=0, atol=1e-12
                )
        with np.load(folder / "endpoint_coarse.npz") as f:
            ref = f["state"]
        checks["state_l2"] = {}
        for case in ("coarse_gauge", "coarse_mirror", "coarse_half", "half"):
            if case == "half":
                with np.load(folder / "endpoint_main.npz") as f:
                    ref = f["state"]
            with np.load(folder / f"endpoint_{case}.npz") as f:
                ref2 = f["state"]
            if case == "coarse_mirror":
                ref2 = ref2[:, :, ::-1] * Z
            err = float(np.linalg.norm(ref - ref2))
            if err > (1.0e-6 if case.endswith("half") else 1.0e-9):
                raise ValueError(f"Endpoint mismatch in {case}")
            checks["state_l2"][case] = err
    return dict(cases=audit, checks=checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=HERE / "results")
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--states", action="store_true")
    parser.add_argument("--save", action="store_true")
    opt = parser.parse_args()
    audit = check(opt.folder, opt.base, opt.states)
    text = json.dumps(audit, indent=2, allow_nan=False)
    if opt.save:
        (opt.folder / "summary.json").write_text(text + "\n", encoding="utf8")
    print(text)
