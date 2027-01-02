"""Validate the archived traces and regenerate comparison.json with only NumPy."""

import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "results"


def check_trace(name):
    z = np.genfromtxt(DATA / f"{name}.csv", delimiter=",", names=True)
    np.testing.assert_allclose(z["time_fs"], np.arange(201) * 0.025, atol=1e-12, rtol=0)
    for col in z.dtype.names:
        if not np.all(np.isfinite(z[col])):
            raise ValueError(f"{name} nonfinite {col}")
    n = int(name[1])
    p = np.stack([z[f"p{i}"] for i in range(n)])
    np.testing.assert_allclose(p[:, 0], np.eye(n)[1], rtol=0, atol=1e-12)
    np.testing.assert_allclose(p.sum(axis=0), z["norm"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(p[3:].sum(axis=0), z["higher"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(z["norm"], 1, rtol=0, atol=1e-8)
    np.testing.assert_allclose(z["energy_eV"], z["energy_eV"][0], rtol=0, atol=1e-6)
    if p.min() < 0 or z["edge"].max() > 1e-4:
        raise ValueError(f"{name} population or boundary diagnostic")
    return z, {
        "peak_p2": float(z["p2"].max()),
        "peak_p2_fs": float(z["time_fs"][z["p2"].argmax()]),
        "p2_at_5_fs": float(z["p2"][-1]),
        "max_added": float(z["higher"].max()),
        "peak_added_fs": float(z["time_fs"][z["higher"].argmax()]) if n > 3 else None,
        "max_edge": float(z["edge"].max()),
        "initial_energy_eV": float(z["energy_eV"][0]),
        "max_energy_drift_eV": float(np.max(abs(z["energy_eV"] - z["energy_eV"][0]))),
        "max_norm_error": float(np.max(abs(z["norm"] - 1))),
    }


def compare():
    traces = {}
    metrics = {}
    for name in ("k3", "k6", "k6_half", "k3_refined", "k6_refined"):
        traces[name], metrics[name] = check_trace(name)
    deltas = {}
    for x, y in (
        ("k3", "k6"),
        ("k3_refined", "k6_refined"),
        ("k6", "k6_half"),
        ("k3", "k3_refined"),
        ("k6", "k6_refined"),
    ):
        deltas[f"{x}_vs_{y}"] = {
            k: float(np.max(abs(traces[x][k] - traces[y][k])))
            for k in ("p0", "p1", "p2", "higher", "mean_R_A", "sd_b_deg")
        }

    for key in ("screen", "screen_refined"):
        d = json.loads((DATA / f"{key}.json").read_text(encoding="utf-8"))
        windows = d["windows"]
        if d["residual_max_Ha"] >= 1e-9 or set(map(int, windows)) != set(range(3, 13)):
            raise ValueError(f"{key} missing roots or large FCI residual")
        for k, w in windows.items():
            if (w["rank_failures"] == 0) != (w["min_link_sv"] >= 1e-6):
                raise ValueError(f"Inconsistent link diagnostic for {key} rank {k}")
            if k in ("3", "6") and w["rank_failures"]:
                raise ValueError(f"Invalid window for {key} rank {k}")
            if k in ("4", "5") and not w["linear_switches"]:
                raise ValueError(f"Missing linear crossing for {key} rank {k}")

    crossing = json.loads((DATA / "crossings.json").read_text(encoding="utf-8"))
    for k in ("4", "5"):
        if (
            np.prod(crossing[k]["signed_gap_eV_endpoints"]) >= 0
            or abs(crossing[k]["difference_eV"]) > 1e-8
        ):
            raise ValueError(f"Missing parity exchange for rank {k}")
    return {"runs": metrics, "max_abs_differences": deltas}


if __name__ == "__main__":
    result = json.dumps(compare(), indent=2, allow_nan=False) + "\n"
    (DATA / "comparison.json").write_text(result, encoding="utf-8")
    print(result)
