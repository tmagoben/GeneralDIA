"""Locate exact symmetry-partner exchanges on the linear cut of the 2D window study."""

import json
from pathlib import Path

import numpy as np
from electronic import chars, solve
from scipy.optimize import brentq, minimize_scalar

from generaldia.beh2_dynamics import EV


def gap(u, n):
    energies, x, _, _ = solve(u, 0, n=n + 2)
    e = energies[n - 1 : n + 1]
    a = x[n - 1 : n + 1].reshape(2, -1)
    mirror = (a * chars(1 << 2)) @ a.T
    if not np.allclose(np.linalg.eigvalsh(mirror), [-1.0, 1.0], atol=1e-8, rtol=0):
        raise ValueError("Reflection labels changed within the tested pair")
    return float((np.diag(mirror) @ (e - e.mean())) * EV)


def check():
    out = {}
    for n, lo in ((4, 2.02), (5, 1.60)):
        point = brentq(gap, lo, lo + 0.02, args=(n,), xtol=1e-13)
        e = solve(point, 0, n=n + 2)[0] * EV
        out[n] = {
            "u_A": float(point),
            "energy_eV": float(e[n]),
            "difference_eV": float(e[n] - e[n - 1]),
            "signed_gap_eV_endpoints": [gap(lo, n), gap(lo + 0.02, n)],
        }

    # Both roots are even under transverse reflection near this local minimum.
    def difference(u):
        levels = solve(u, 0, n=7)[0]
        return EV * (levels[6] - levels[5])

    fit = minimize_scalar(
        difference, method="bounded", bounds=(1.76, 1.82), options={"xatol": 1.0e-11}
    )
    if not fit.success:
        raise RuntimeError("Gap minimization failed")
    _, vectors, *_ = solve(fit.x, 0, n=7)
    pair = vectors[5:7].reshape(2, -1)
    parity = np.linalg.eigvalsh((pair * chars(1 << 2)) @ pair.T)
    np.testing.assert_allclose(parity, [1, 1], rtol=0, atol=1e-8)
    out[6] = {
        "u_A": float(fit.x),
        "linear_min_gap_eV": float(fit.fun),
        "reflection_parities": [1, 1],
    }
    return out


if __name__ == "__main__":
    path = Path(__file__).resolve().parent / "results"
    path.mkdir(exist_ok=True)
    result = json.dumps(check(), indent=2, allow_nan=False) + "\n"
    (path / "crossings.json").write_text(result, encoding="utf-8")
    print(result)
