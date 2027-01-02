"""Independent quadrature test and per-endpoint numerical diagnostics."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from refine import HERE, MESHES, direction, kernel, nodes, spectrum


def synthetic():
    """Cross-check compressed quadrature against explicit sine matrices and eigh."""
    rng = np.random.default_rng(25)
    grid = (6, 8, 7)
    bands = tuple(2 * n - 1 for n in grid)
    pair = rng.normal(size=(2, 5, 7, 6)) + 1j * rng.normal(size=(2, 5, 7, 6))
    pair *= np.sqrt(0.91) / np.linalg.norm(pair)
    coeff = spectrum(pair, bands)

    def h(q):
        u, v, a = np.meshgrid(*q, indexing="ij")
        return np.stack([u - 1.769 + 0.07 * a**2, v * (1 + u - 0.6 * a**2)])

    source = nodes(grid, False)
    ref = source, h(source)
    fine = (14, 18, 16)
    errors = {}
    for mid in (False, True):
        test = 0.5 * np.sum(abs(pair) ** 2) + np.vdot(kernel(ref, fine, mid, bands), coeff)
        q = nodes(fine, mid)
        if not mid:
            q = tuple(t[1:-1] for t in q)
        d, w = h(q)
        ham = np.array([[d, w], [w, -d]]).transpose(2, 3, 4, 0, 1)
        e = np.linalg.eigh(ham)[1][..., -1]
        waves = pair.copy()
        for axis, (n, m) in enumerate(zip(grid, fine, strict=True), 1):
            k = np.arange(1, n)
            x = (np.arange(m) + 0.5) / m if mid else np.arange(1, m) / m
            old = np.sqrt(2 / n) * np.sin(np.pi * np.outer(k / n, k))
            new = np.sqrt(2 / m) * np.sin(np.pi * np.outer(x, k))
            waves = np.moveaxis(np.tensordot(new @ old.T, waves, axes=(1, axis)), 0, axis)
        expected = np.sum(abs(np.einsum("...c,c...->...", e, waves)) ** 2)
        np.testing.assert_allclose(test, expected, rtol=0, atol=2e-13)
        errors["midpoint" if mid else "interior"] = float(abs(test - expected))
    with np.testing.assert_raises(ValueError):
        direction(np.zeros((2, 2)))
    with np.testing.assert_raises(ValueError):
        spectrum(pair, (10, 15, 13))
    return errors


def read_cases(path):
    models = {}
    with path.open(encoding="utf8") as fh:
        for raw in csv.DictReader(fh):
            case, model, rule = (raw.pop(k) for k in ("case", "model", "rule"))
            grid = tuple(int(raw.pop(k)) for k in ("nu", "nv", "na"))
            row = {k: float(v) for k, v in raw.items() if v}
            if not np.isfinite(list(row.values())).all():
                raise ValueError("Nonfinite observation")
            values = [row["p0"], row["p1"], row["p_lower"], row["p_upper"]]
            if min(values) < -1e-12 or max(values) > 1 + 1e-12:
                raise ValueError("Invalid occupation")
            np.testing.assert_allclose(sum(values), row["norm"], rtol=0, atol=2e-12)
            np.testing.assert_allclose(sum(values[2:]), row["pair_mass"], rtol=0, atol=2e-12)
            np.testing.assert_allclose(row["norm"], 1.0, rtol=0, atol=1e-9)
            if (row["k"] < 4 and row["p0"]) or (row["k"] < 3 and row["p1"]):
                raise ValueError("Unexpected omitted rank")
            key = (model, rule, *grid)
            book = models.setdefault(case, {})
            if key in book:
                raise ValueError("Duplicate quadrature")
            book[key] = row
    if not models:
        raise ValueError("No endpoint populations")
    return models


def checks(cases, history=None):
    results = {}
    final = ("dev24", "midpoint", *MESHES[-1])
    mid = ("dev24", "midpoint", 336, 384, 128)
    alt = ("dev25", "midpoint", 336, 384, 128)
    for case, book in sorted(cases.items()):
        row = book[final]
        for mesh in MESHES:
            for rule in ("midpoint", "interior"):
                other = book[("dev24", rule, *mesh)]
                for key in row.keys() - {"p_upper", "p_lower"}:
                    if row[key] != other[key]:
                        raise ValueError("Changed input data")
        upper = row["p_upper"]
        diag = dict(
            p0=row["p0"],
            p1=row["p1"],
            p2=row["p_lower"],
            p3=upper,
            native_fit=row["p_upper_native"],
            placement_abs=abs(upper - book[("dev24", "interior", *MESHES[-1])]["p_upper"]),
            transverse_abs=abs(upper - book[("dev24", "midpoint", *MESHES[-2])]["p_upper"]),
            axial_abs=abs(
                book[mid]["p_upper"] - book["dev24", "midpoint", 336, 384, 96]["p_upper"]
            ),
        )
        if "p_upper_direct" in row:
            direct = row["p_upper_direct"]
            diag.update(
                native_direct=direct,
                native_fit_abs=abs(direct - row["p_upper_native"]),
                interpolant_abs=abs(book[alt]["p_upper"] - book[mid]["p_upper"]),
            )
        if history is not None:
            if "p_upper_direct" not in row:
                raise ValueError("Use --links during refinement to check the time histories")
            with (history / f"{case}.csv").open(encoding="utf8") as fh:
                end = list(csv.DictReader(fh))[-1]
            np.testing.assert_allclose(
                [float(end[k]) for k in ("p0", "p1", "p3")],
                [row["p0"], row["p1"], row["p_upper_direct"]],
                atol=2e-12,
                rtol=0,
            )
        results[case] = diag
    contrasts = {}
    for a, b in (
        ("main", "pair"),
        ("main", "three"),
        ("three", "pair"),
        ("main", "frozen"),
        ("main", "equal_energy"),
        ("main", "half"),
        ("main", "no_metric"),
        ("pair", "pair_transport"),
        ("pair_transport", "frozen"),
        ("main", "matched"),
        ("main", "coarse"),
        ("pair", "coarse_pair"),
        ("three", "coarse_three"),
        ("no_metric", "coarse_no_metric"),
        ("pair_transport", "coarse_pair_transport"),
        ("frozen", "coarse_frozen"),
        ("matched", "coarse_matched"),
        ("coarse", "coarse_gauge"),
        ("coarse", "coarse_mirror"),
        ("coarse", "coarse_half"),
        ("coarse", "coarse_pair"),
        ("coarse", "coarse_three"),
        ("coarse", "coarse_no_metric"),
        ("coarse", "coarse_frozen"),
        ("coarse_three", "coarse_pair"),
        ("coarse_pair", "coarse_pair_transport"),
        ("coarse_pair_transport", "coarse_frozen"),
        ("coarse", "coarse_matched"),
    ):
        if a not in cases or b not in cases:
            continue
        delta = results[a]["p3"] - results[b]["p3"]

        def difference(k, left=a, right=b):
            return cases[left][k]["p_upper"] - cases[right][k]["p_upper"]

        spanned = [
            difference(("dev24", rule, *mesh))
            for mesh in MESHES[-2:]
            for rule in ("midpoint", "interior")
        ]
        contrast = dict(
            delta_p3=delta, max_shift_last_two_meshes=max(abs(d - delta) for d in spanned)
        )
        if alt in cases[a] and alt in cases[b]:
            contrast["interpolant_abs"] = abs(difference(alt) - difference(mid))
        contrasts[f"{a} - {b}"] = contrast
    return dict(cases=results, contrasts=contrasts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=HERE / "results")
    cli.add_argument("--history", type=Path)
    cli.add_argument("--save", action="store_true")
    cli.add_argument("--synthetic-only", action="store_true")
    args = cli.parse_args()
    report = dict(synthetic_abs=synthetic())
    if not args.synthetic_only:
        report.update(checks(read_cases(args.folder / "populations.csv"), args.history))
        legacy = args.folder / "dev24.csv"
        if legacy.exists():
            report["dev24"] = checks(read_cases(legacy))
    data = json.dumps(report, indent=2, allow_nan=False)
    if args.save:
        (args.folder / "audit.json").write_text(data + "\n", encoding="utf8")
    print(data)
