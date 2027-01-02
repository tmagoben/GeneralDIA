"""Validate sparse H3+ transport on six new paths. All ratios are fractions."""

from __future__ import annotations

import argparse
import json
import math
import platform
import runpy
from functools import reduce
from hashlib import sha256
from importlib.metadata import version
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

from generaldia.electronic_structure.fci_dipoles import FCIDipoleBackend
from generaldia.electronic_structure.h3plus_frames import singlet_frame
from generaldia.electronic_structure.h3plus_gram import singlet_columns, singlet_gram
from generaldia.h3plus_manifold import anchor_operators, fit_manifold
from generaldia.h3plus_sparse import (
    MIN_AXIS_RATIO,
    RANK_RTOL,
    distortion_ratio,
    fit_sparse_transport,
    select_landmarks,
)
from generaldia.h3plus_transport import fit_transport

ROOT = Path(__file__).resolve().parents[1]
D = runpy.run_path(str(ROOT / "examples/22_h3plus_transport.py"))
ANCHORS = D["ANCHORS"]
SIZES = D["SIZES"]
# Comparability is a scientific result, not a prerequisite for reporting a run.
LIMITS = dict(worst_excess=1e-4, loss_mae=1e-7, spectrum_rad=2e-3)


def fresh_paths():
    """Three enclosing and three non-enclosing breathing curves, 28 edges each."""
    paths = {}
    theta = 0.316 + np.arange(28) * math.pi / 14
    for bond, angle in [(0.861, 0.53), (0.876, -0.82), (0.889, 1.21)]:
        for name, center, rx, ry in [
            ("around", 0.0, 0.054, 0.042),
            ("displaced", 0.049, 0.016, 0.012),
        ]:
            z = center + rx * np.cos(theta) + 1j * ry * np.sin(theta)
            z += 0.003 * np.exp(-2j * theta + 0.31j)
            z *= np.exp(1j * angle)
            radius = bond + 0.0035 * np.sin(3 * theta + 0.8) + 0.001 * np.cos(2 * theta + angle)
            paths[f"{name}-{bond}"] = np.stack(
                [
                    D["DEV10"]["aligned_triangle"](b, q.real, q.imag)
                    for b, q in zip(radius, z, strict=True)
                ]
            )
    return paths


def geometry_split():
    train, previous = D["split_geometries"]()
    paths = fresh_paths()
    keys = D["DEV10"]["geometry_keys"]
    old = np.concatenate([train, *previous["original"].values(), *previous["new"].values()])
    test = np.concatenate(list(paths.values()))
    if len(keys(test)) != len(test) or keys(old) & keys(test):
        raise ValueError("duplicate or leaked path geometry")
    return train, paths


def spectrum(s):
    """Sorted absolute principal angles of the polar Wilson product (radians)."""
    u, sigma, vt = np.linalg.svd(s)
    if sigma.min() < 1e-8 or sigma.max() > 1 + 1e-9:
        raise ValueError("singular or noncontractive overlap")
    cycle = reduce(np.matmul, u @ vt)
    return np.sort(np.abs(np.angle(np.linalg.eigvals(cycle))))


def operator_fits(train, frames, cols):
    """Fit the same operators once from the three ordered anchor columns."""
    e = np.stack([f.energies for f in frames])
    mu = np.stack([f.dipoles[:, :6, :6] for f in frames])
    if e.shape[1] > 6 and (e[:, 6] - e[:, 5]).min() < D["GATES"]["minimum_isolation_hartree"]:
        raise ValueError("unresolved six-state boundary")
    ops = {}
    for a in range(3):
        for k in SIZES:
            labels = cols[:, a].swapaxes(-1, -2)
            matrices, _ = anchor_operators(labels, e[:, :6], mu, k)
            ops[k, a] = fit_manifold(train, matrices)
    return ops


def fit_models(train, basis, compare, draws, landmarks, *, prefixes=range(6, 11)):
    """Fit the requested prefixes before computing the optional dense comparator."""
    start = perf_counter()
    frames = [singlet_frame(x, basis) for x in train]
    end = perf_counter()
    ids = select_landmarks(train, [0, 1, 2], landmarks)
    cols = singlet_columns(frames, ids)
    sparse_time = perf_counter() - end
    ops = operator_fits(train, frames, cols)
    models, info = {}, {}

    def sparse(name, chosen, observed):
        models[name] = {}
        counts = {}
        for k in SIZES:
            for a in range(3):
                fit = fit_sparse_transport(train, observed[:, :, :k, :k], chosen, a)
                models[name][k, a] = fit.transport
                counts[f"{k}/{ANCHORS[a]}"] = dict(
                    rank=fit.rank,
                    condition=fit.retained_condition,
                    min_anchor_sv=fit.minimum_anchor_singular,
                )
        info[name] = dict(
            ids=chosen, axis_ratio=fit.axis_ratio, pairs=fit.distinct_pairs, diagnostics=counts
        )

    sparse(f"selected{landmarks}", ids, cols)
    times = dict(singlets=end - start, selected_columns=sparse_time)
    rejected = {}
    if compare:
        for m in prefixes:
            sparse(f"selected{m}", ids[:m], cols[:, :m])
        start = perf_counter()
        gram = singlet_gram(frames)
        times["dense_gram"] = perf_counter() - start
        if not np.allclose(gram[:, ids], cols, atol=1e-10, rtol=0):
            raise ValueError("rectangular and dense integrals disagree")
        models["dense"] = {
            (k, a): fit_transport(train, gram[:, :, :k, :k], a) for k in SIZES for a in range(3)
        }
        info["dense"] = {"pairs": len(train) * (len(train) - 1) // 2}
        # Read only the specified columns of the dense comparator for random trials.
        for seed in range(200, 200 + draws):
            rnd = [
                0,
                1,
                2,
                *np.random.default_rng(seed)
                .choice(np.arange(3, len(train)), size=8, replace=False)
                .tolist(),
            ]
            for m in (6, 9, 11):
                label = f"random{m}_{seed}"
                ratio = distortion_ratio(train, rnd[:m])
                if ratio < MIN_AXIS_RATIO:
                    rejected[label] = dict(ids=rnd[:m], axis_ratio=ratio)
                else:
                    sparse(label, rnd[:m], gram[:, rnd[:m]])
    return ops, models, info, times, rejected


def predict(operators, models, xyz):
    predictions = {}
    for key, ops in operators.items():
        matrices = ops.predict(xyz)
        e, v = np.linalg.eigh(matrices[:, 0])
        vt = v.swapaxes(-1, -2)
        d = (vt[:, None] @ matrices[:, 1:] @ v[:, None])[:, :, 0, 1:3]
        links = {}
        for label, row in models.items():
            frame = row[key].frames(xyz)
            states = frame @ v
            links[label] = states.swapaxes(-1, -2) @ np.roll(states, -1, axis=0)
        predictions[key] = (e, d, links)
    return predictions


def assess(predictions, ref, phase):
    e, _, overlaps, target = ref
    records = {}
    ok = D["topology"](e, overlaps, phase)["pass"]
    norms = np.linalg.norm(target.numpy(), axis=(1, 2))
    for k in SIZES:
        physical_angles = spectrum(overlaps[:, :k, :k])
        scores = [D["score"](predictions[k, a], ref, phase) for a in range(3)]
        outputs = {}
        for label in scores[0]["modes"]:
            rows = [s["modes"][label] for s in scores]
            vec = [np.asarray(r["vectors_e_bohr"]) for r in rows]
            differences = [
                np.linalg.norm(x - y, axis=(1, 2)) / norms for x, y in combinations(vec, 2)
            ]
            angles = [spectrum(predictions[k, a][2][label]) for a in range(3)]
            passed = all(r["pass"] for r in rows) and all(
                val <= D["GATES"][key] for s in scores for key, val in s["static_errors"].items()
            )
            if not label.startswith("random"):
                ok = ok and passed
            outputs[label] = dict(
                errors=[r["relative_errors"] for r in rows],
                spread=float(np.max(differences)),
                loss_mae=float(np.mean([r["omitted_weight_mae"] for r in rows])),
                spectrum_rad=float(np.abs(np.stack(angles) - physical_angles).max()),
                passed=bool(passed),
            )
            if not label.startswith("random"):
                outputs[label].update(angles=np.stack(angles).tolist(), by_anchor=rows)
        records[str(k)] = dict(
            physical_angles=physical_angles.tolist(),
            physical_projection_loss=D["loss"](overlaps[:, :k, :k]).tolist(),
            models=outputs,
            static=[s["static_errors"] for s in scores],
        )
    return dict(target=target.tolist(), records=records, passed=bool(ok))


def summary(paths, labels):
    results = {}
    for size in map(str, SIZES):
        result = {}
        for label in labels:
            rows = [p["records"][size]["models"][label] for p in paths.values()]
            errors = np.array([r["errors"] for r in rows])
            result[label] = dict(
                worst=float(errors.max()),
                rms=float(np.mean(errors**2) ** 0.5),
                spread=max(r["spread"] for r in rows),
                loss_mae=float(np.mean([r["loss_mae"] for r in rows])),
                spectrum_rad=max(r["spectrum_rad"] for r in rows),
                passed=all(r["passed"] for r in rows),
            )
        if "dense" in result:
            for label, row in result.items():
                if label != "dense":
                    row["retention"] = dict(
                        optical=row["worst"] <= result["dense"]["worst"] + LIMITS["worst_excess"],
                        loss=row["loss_mae"] <= LIMITS["loss_mae"],
                        spectrum=row["spectrum_rad"] <= LIMITS["spectrum_rad"],
                    )
                    row["retained"] = row["passed"] and all(row["retention"].values())
        results[size] = result
    return results


def benchmark(basis, compare=False, draws=0, check_fci=False, landmarks=11):
    if landmarks not in range(6, 12) or (compare and landmarks != 11):
        raise ValueError("choose 6-11 standalone landmarks or 11 for the full comparison")
    if not 0 <= draws <= 100 or (draws and not compare):
        raise ValueError("use --compare-dense for 1 to 100 random draws")
    train, paths = geometry_split()
    ops, models, info, times, rejected = fit_models(train, basis, compare, draws, landmarks)
    out = {}
    if check_fci:
        backend = FCIDipoleBackend(
            basis=basis, n_states=4, charge=1, conv_tol=1e-11, max_orbitals=8
        )
    for name, y in paths.items():
        pred = predict(ops, models, y)
        ref = D["physical_reference"](y, basis)
        out[name] = assess(pred, ref, 0 if name.startswith("displaced") else math.pi)
        if check_fci:
            independent = D["DEV10"]["physical_loop"](backend, y, name)[-1]
            delta = D["max_difference"](independent.numpy(), ref[-1].numpy())
            if delta > D["GATES"]["reference_atol_e_bohr"]:
                raise ValueError("independent FCI disagreement")
            out[name]["fci_max_abs_e_bohr"] = delta
    return dict(
        basis=basis,
        training_frames=len(train),
        seconds=times,
        designs=info,
        rejected=rejected,
        paths=out,
        summary=summary(out, models),
        passed=all(v["passed"] for v in out.values()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compare-dense", action="store_true")
    p.add_argument(
        "--landmarks",
        type=int,
        choices=range(6, 12),
        default=11,
        help="standalone budget; --compare-dense evaluates all six budgets",
    )
    p.add_argument("--draws", type=int, default=0)
    p.add_argument("--check-fci", action="store_true")
    p.add_argument("--summary", action="store_true")
    args = p.parse_args()
    results = [
        benchmark(b, args.compare_dense, args.draws, args.check_fci, args.landmarks)
        for b in ("sto-3g", "6-31g")
    ]
    train, paths = geometry_split()
    files = [
        Path(__file__),
        *ROOT.glob("examples/2[012]_*.py"),
        *ROOT.glob("generaldia/h3plus*.py"),
        ROOT / "generaldia/topology.py",
        *ROOT.glob("generaldia/electronic_structure/*.py"),
    ]
    report = dict(
        schema="generaldia.h3plus-sparse.v1",
        results=results,
        retention_limits=LIMITS,
        axis_floor=MIN_AXIS_RATIO,
        rank_rtol=RANK_RTOL,
        physical_gates=D["GATES"],
        python=platform.python_version(),
        versions={k: version(k) for k in ("numpy", "torch", "pyscf", "generaldia")},
        source_sha256={
            f.resolve().relative_to(ROOT).as_posix(): sha256(f.read_bytes()).hexdigest()
            for f in files
        },
        train_sha256=sha256(train.astype("<f8").tobytes()).hexdigest(),
        paths_angstrom={k: v.tolist() for k, v in paths.items()},
        passed=all(r["passed"] for r in results),
    )
    output = {r["basis"]: r["summary"] for r in results} if args.summary else report
    print(json.dumps(output, allow_nan=False, sort_keys=True, indent=2))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
