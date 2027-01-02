"""Independent checks of population, symmetry, topology and convergence."""

import argparse
import json
from pathlib import Path

import numpy as np
from pair import fit

HERE = Path(__file__).resolve().parent
EV = 27.21138624598


def require(value, msg):
    if not value:
        raise ValueError(msg)


def peak(a):
    return float(np.max(np.abs(a)))


def read(folder, name):
    z = np.genfromtxt(
        folder / f"{name}.csv", delimiter=",", names=True, dtype=None, encoding="utf8"
    )
    for k in z.dtype.names:
        if z[k].dtype.kind in "fiu":
            require(np.isfinite(z[k]).all(), f"Invalid {name}.{k}")
    return z


def electronic(folder):
    z = read(folder, "seam")
    require(len(z) == 8 and peak(z["gap_eV"]) < 1e-8 and z["outer_gap_eV"].min() > 2.0, "Seam")
    np.testing.assert_allclose(
        z["a_A"], [0, 0.04, 0.08, 0.12, 0.16, 0.2, 0.24, -0.12], atol=1e-12, rtol=0
    )
    require(min(z["du_eV_A"].min(), z["dv_eV_A"].min()) > 4.0, "Slopes")
    require(abs(z["u_A"][0] - 1.82102987278889) < 1e-9, "Equal-bond limit")
    for name in ["energy_eV", "u_A", "original_u_gap_eV"]:
        require(abs(z[name][-1] - z[name][3]) < 1e-9, "Mirror crossing")
    for n in (12, 24):
        for kind, sign in [("encircling", -1), ("shifted", 1)]:
            require(z[f"{kind}{n}_min"].min() > 0.5, "Loop conditioning")
            for index in [2, 3]:
                require(np.all(z[f"{kind}{n}_rank{index}"] == sign), "Loop phase")
    probes = read(folder, "probes")
    require(len(probes) == 104 and probes["full_gap_eV"].min() > 0, "Probe gap")
    require(peak(probes["sector_error_eV"]) < 1e-8, "Ground state in wrong sector")
    region = probes[probes["region"] == "packet"]
    require(
        len(region) == 64
        and peak(region["quintic_error_eV"]) < 1e-5
        and peak(probes["quintic_error_eV"]) < 5e-5,
        "Ground-state fit",
    )
    with np.load(HERE / "data" / "volume.npz") as d:
        require(
            d["residual"].max() < 1e-8 and d["gap"].min() > 0 and np.isfinite(d["energy"]).all(),
            "Unresolved ground-state grid",
        )
    with np.load(HERE / "data" / "pair.npz") as d:
        require(float(d["residual"]) < 1e-8 and float(d["outer_gap"]) > 0.005, "Electronic pair")
        require(np.min(d["fields"][..., 3]) > 0.1, "Rank of pair projection")
        fields = d["direct"]
        tests = d["probes"]
    errors = []
    for index in range(3):
        estimate = np.array([fit([u], [v], [a], index)[:, 0, 0, 0] for u, v, a in tests])
        errors.append(peak(estimate[:, :3] - fields[:, index, :3]) * EV)
    require(max(errors) < 1e-5, "Pair interpolation error")
    return dict(
        max_pair_entry_errors_eV=errors,
        max_sector_error_eV=peak(probes["sector_error_eV"]),
        max_packet_error_eV=peak(region["quintic_error_eV"]),
        max_all_error_eV=peak(probes["quintic_error_eV"]),
        shift_at_024_A=z["u_A"][6] - z["u_A"][0],
        gap_at_old_u_eV=z["original_u_gap_eV"][6],
    )


def load_runs(folder, names, pair=False):
    runs = {}
    results = {}
    for name in names:
        z = read(folder, ("pair_" if pair else "") + name)
        np.testing.assert_allclose(
            z["time_fs"],
            np.arange(101) * 0.0125 if pair else np.arange(201) * 0.2,
            atol=1e-13,
            rtol=0,
        )
        norm = peak(z["norm"] - 1)
        energy = peak(z["energy_eV"] - z["energy_eV"][0])
        require(norm < 1e-9 and energy < 1e-6, f"Conservation in {name}")
        edge = peak(z["edge"])
        require(edge < 1e-5 or name in ("smaller", "narrow"), f"Boundary in {name}")
        results[name] = dict(max_norm_error=norm, max_energy_drift_eV=energy, max_edge=edge)
        runs[name] = z
        if pair:
            np.testing.assert_allclose(z["p_lower"] + z["p_upper"], z["norm"], atol=1e-11, rtol=0)
            require(min(z["p_lower"].min(), z["p_upper"].min()) >= 0, "Negative population")
            results[name].update(
                initial_upper=z["p_upper"][0],
                final_upper=z["p_upper"][-1],
                max_upper_change_vs_main=peak(z["p_upper"] - runs["main"]["p_upper"]),
                max_weak=peak(z["weak"]),
                max_very_weak=peak(z["very_weak"]),
            )
        else:
            np.testing.assert_allclose(
                z["plus_A"] - z["minus_A"], z["difference_A"], atol=1e-12, rtol=0
            )
            require(z["axial_purity"].min() > 0 and z["axial_purity"].max() < 1 + 1e-9, "Purity")
            results[name].update(
                min_axial_purity=z["axial_purity"].min(),
                max_bond_difference_change_A=peak(z["difference_A"] - runs["main"]["difference_A"]),
                max_purity_change=peak(z["axial_purity"] - runs["main"]["axial_purity"]),
            )
    return runs, results


def audit(folder, probes):
    out = {"electronic": electronic(probes)}
    g, o = load_runs(
        folder,
        ["main", "coarse", "fine", "half", "mirror", "cubic", "separable", "smaller", "narrow"],
    )
    a = g["main"]
    out["ground"] = o
    np.testing.assert_allclose(a["plus_A"], g["mirror"]["minus_A"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(a["minus_A"], g["mirror"]["plus_A"], atol=1e-10, rtol=0)
    require(peak(g["separable"]["axial_purity"] - 1) < 1e-9, "Separable limit")
    for key in ("fine", "half", "coarse", "cubic", "smaller"):
        require(
            o[key]["max_bond_difference_change_A"] < 1e-5 and o[key]["max_purity_change"] < 1e-4,
            key,
        )
    z = a["difference_A"]
    idx = np.flatnonzero(z[1:] * z[:-1] < 0)
    out["bond_exchanges_fs"] = (a["time_fs"][idx] - 0.2 * z[idx] / (z[idx + 1] - z[idx])).tolist()
    p, r = load_runs(
        folder,
        ["main", "fine", "half", "left", "right", "cubic", "centered", "matched", "matched_fine"],
        True,
    )
    out["pair"] = r
    for key in ["matched", "matched_fine"]:
        require(abs(p[key]["energy_eV"][0] - p["main"]["energy_eV"][0]) < 1e-9, "Match")
        require(peak(p[key]["a_A"]) < 1e-10, "Axial symmetry")
    require(
        r["half"]["max_upper_change_vs_main"] < 1e-8
        and r["fine"]["max_upper_change_vs_main"] < 0.004,
        "Pair refinement",
    )
    require(r["main"]["max_weak"] < 0.01, "Review frame coverage")
    for k, h in [("main", "matched"), ("fine", "matched_fine")]:
        delta = p[k]["p_upper"] - p[h]["p_upper"]
        out["offset_effect_" + k] = {"endpoint": delta[-1], "max_abs": peak(delta)}
    data = read(folder, "project")
    require(len(data) == 30 and peak(data["norm"] - 1) < 1.0e-9, "Endpoint quadrature")
    endpoint = {}
    for name in ("main", "matched", "fine", "matched_fine"):
        d = data[data["case"] == name]
        np.testing.assert_allclose(d["p_upper"][0], p[name]["p_upper"][-1], atol=1e-11, rtol=0)
        require((d["nu"][-1], d["nv"][-1], d["na"][-1]) == (336, 384, 96), "Missing refinement")
        endpoint[name] = d["p_upper"][-1]
    for loose, tight in [("main", "fine"), ("matched", "matched_fine")]:
        a = data[data["case"] == loose][1:]
        b = data[data["case"] == tight]
        require(peak(a["p_upper"] - b["p_upper"]) < 1.0e-7, "Propagation sensitivity")
    out["refined_endpoint"] = endpoint
    out["refined_difference"] = endpoint["fine"] - endpoint["matched_fine"]
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=HERE / "results")
    cli.add_argument("--electronic", type=Path, default=HERE / "results")
    args = cli.parse_args()
    print(json.dumps(audit(args.folder, args.electronic), indent=2, allow_nan=False))
