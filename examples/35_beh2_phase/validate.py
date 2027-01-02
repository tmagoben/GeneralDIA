"""Audit recorded observables, sign topology, symmetry and current conservation."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import simpson

HERE = Path(__file__).resolve().parent
CI = 1.8210298727888907
TIME = 0.025 * np.arange(201)
EDGE = 1e-5


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    a = np.genfromtxt(path, names=True, delimiter=",")
    np.testing.assert_allclose(a["time_fs"], TIME, atol=1e-13, rtol=0)
    for k in a.dtype.names:
        require(np.isfinite(a[k]).all(), f"{path}: nonfinite {k}")
    return a


def size(x):
    return float(np.max(abs(x)))


def flow(path):
    a = read(path / "flow.csv")
    b = read(HERE / "data" / "dev22.csv")
    for name in ("p0", "p1", "p2", "p_right"):
        col = name if name != "p_right" else "p_beyond_ci"
        np.testing.assert_allclose(a[name], b[col], atol=1e-9, rtol=0)
    require(b["edge_mass"].max() < EDGE, "dev22 edge warning")
    j = a["net_flux_fs"]
    # Composite Simpson integration at every even-indexed observation.
    incr = 0.025 / 3 * (j[:-2:2] + 4 * j[1::2] + j[2::2])
    residual = size(np.cumsum(incr) - (a["p_right"][2::2] - a["p_right"][0]))
    require(residual < 1e-5, "Current fails discrete continuity check")
    defect = size(a["positive_v_fs"] + a["negative_v_fs"] - j)
    require(defect < 5e-4, "Local current disagrees with flux")
    return dict(
        max_continuity_error_even_samples=residual,
        max_flux_difference_per_fs=defect,
        peak_flux_per_fs=j.max(),
        peak_flux_fs=TIME[j.argmax()],
        peak_p2=a["p2"].max(),
        peak_p2_fs=TIME[a["p2"].argmax()],
        p2_final=a["p2"][-1],
        right_final=a["p_right"][-1],
        integrated_flux=simpson(j, x=TIME),
        integrated_pos_v=simpson(a["positive_v_fs"], x=TIME),
        integrated_neg_v=simpson(a["negative_v_fs"], x=TIME),
    )


def topology(stride):
    with np.load(HERE / "data" / f"scalar{stride}.npz") as f:
        u, v, s, t, e, r = (f[k] for k in ("u", "v", "su", "sv", "e", "residual"))
    require(np.min(np.diff(e, axis=-1)) > 0 and 0 <= r < 1e-9, "Unresolved scalar sheet")
    floor = min(abs(s).min(), abs(t).min())
    require(floor > 0.1 and max(abs(s).max(), abs(t).max()) <= 1 + 1e-9, "Check scalar link")
    loops = s[:, :-1] * t[1:] * s[:, 1:] * t[:-1]
    sites = np.argwhere(loops < 0)
    require(sites.shape == (1, 2), "Expected one negative loop")
    i, j = sites[0]
    require(u[i] < CI < u[i + 1] and v[j] < 0 < v[j + 1], "Wrong cell")
    # Parallel transport from the first column, then along u. Exactly one
    # ray of negative v links must survive this local change of signs.
    a = np.ones((len(u), len(v)))
    a[0, 1:] = np.cumprod(np.sign(t[0]))
    a[1:] = a[0] * np.cumprod(np.sign(s), axis=0)
    np.testing.assert_array_equal(a[:-1] * s * a[1:], abs(s))
    expected = abs(t)
    expected[i + 1 :, j] *= -1
    np.testing.assert_array_equal(a[:, :-1] * t * a[:, 1:], expected)
    return dict(min_overlap=floor, max_residual=float(r), defect_cell=sites[0].tolist())


def scalar(path):
    out = {f"grid{x}": topology(x) for x in [1, 2]}
    for label in ["berry", "positive"]:
        a, b, c = [read(path / f"{label}{x}.csv") for x in ["1", "2", "1_half"]]
        for key, d in zip(["fine", "coarse", "dt_half"], [a, b, c], strict=True):
            require(size(d["norm"] - 1) < 1e-8, "Norm drift")
            drift = size(d["energy_eV"] - d["energy_eV"][0])
            require(drift < 1e-3, "Large energy drift")
            require(
                np.all(
                    (d["strip"] >= 0)
                    & (d["strip"] <= d["band"])
                    & (d["band"] <= d["right"] + 1e-12)
                ),
                "Inconsistent detector populations",
            )
            require(d["edge"][:121].max() < EDGE, "Review 3 fs observation")
            bad = TIME[d["edge"] > EDGE]
            out[label + "_" + key] = dict(
                strip_3fs=d["strip"][120],
                band_3fs=d["band"][120],
                initial_eV=d["energy_eV"][0],
                energy_drift_eV=drift,
                edge_3fs=d["edge"][120],
                first_edge_warning_fs=bad[0] if len(bad) else None,
                edge_5fs=d["edge"][-1],
                norm_error=size(d["norm"] - 1),
            )
        with np.load(path / f"{label}1_3fs.npz") as f:
            u, v, rho = f["u"], f["v"], f["density"]
        area = np.diff(u)[0] * np.diff(v)[0]
        strip = (u[:, None] > CI + 0.12) & (u[:, None] < CI + 0.48) & (abs(v)[None, :] < 0.06)
        np.testing.assert_allclose(
            [rho.sum() * area, rho[strip].sum() * area], [1, a["strip"][120]], atol=1e-9, rtol=0
        )
        band = (u > CI + 0.12) & (u < CI + 0.48)
        out[label + "_fine"]["width_scan_3fs"] = {
            str(w): float(rho[band][:, abs(v) < w].sum() * area)
            for w in (0.02, 0.04, 0.06, 0.08, 0.1)
        }
        out[label + "_convergence_through_3fs"] = dict(
            max_dt_half_delta=size((a["strip"] - c["strip"])[:121]),
            max_coarse_delta=size((a["strip"] - b["strip"])[:121]),
        )
        require(
            out[label + "_convergence_through_3fs"]["max_dt_half_delta"] < 2e-5,
            "Time refinement changes central signal",
        )
    for key in ["fine", "coarse", "dt_half"]:
        p, q = (out[label + "_" + key] for label in ["berry", "positive"])
        require(abs(p["initial_eV"] - q["initial_eV"]) < 1e-10, "Mismatched launch energies")
        out[key + "_contrast_3fs"] = q["strip_3fs"] - p["strip_3fs"]
    return out


def interference(path):
    out = {}
    labels = ["inphase", "antiphase", "mixture"]
    for i in (1, 2):
        a = read(path / f"interference{i}.csv")
        s = a["initial_overlap"]
        require(0 < s.min() <= s.max() < 1 and np.ptp(s) < 1e-12, "Invalid launch overlap")
        for k in [
            "mirror_error",
            "overlap_error",
            "inphase_lower_axis_Ainv",
            "antiphase_upper_axis_Ainv",
        ]:
            require(size(a[k]) < 1e-9, k)
        mixed = ((1 + s) * a["inphase_p2"] + (1 - s) * a["antiphase_p2"]) / 2
        np.testing.assert_allclose(mixed, a["mixture_p2"], atol=1e-10, rtol=0)
        for label in labels:
            require(size(a[label + "_norm"] - 1) < 1e-8, "Mirror norm")
            require(a[label + "_edge"].max() < EDGE, "Mirror boundary")
            p = a[label + "_p2"]
            out[f"{label}{i}"] = dict(
                p2_final=p[-1],
                peak=p.max(),
                peak_fs=TIME[p.argmax()],
                edge_max=a[label + "_edge"].max(),
            )
        if i == 1:
            fine = a
    out["max_coarse_delta"] = max(size(a[k + "_p2"] - fine[k + "_p2"]) for k in labels)
    out["overlap"] = s[0]
    out["mirror_error"] = size(fine["mirror_error"])
    return out


def audit(path):
    return dict(flow=flow(path), interference=interference(path), scalar=scalar(path))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=HERE / "results")
    args = cli.parse_args()
    print(json.dumps(audit(args.folder), indent=2, allow_nan=False))
