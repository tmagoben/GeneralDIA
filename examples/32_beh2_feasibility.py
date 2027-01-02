"""BeH2 feasibility on three coordinate axes and a mixed path. See DEV20_PROTOCOL.md."""

import argparse
import json
import platform
import runpy
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np

import generaldia as gd
from generaldia.electronic_structure.determinant_frames import determinant_frame
from generaldia.electronic_structure.determinant_overlaps import (
    DeterminantColumnReader,
    determinant_overlap,
)

HERE = Path(__file__).resolve().parent
T = runpy.run_path(str(HERE / "beh2_transport.py"))
CHECK = runpy.run_path(str(HERE / "beh2_checks.py"))
TRAIN = T["TRAIN"]
DIRECTIONS = T["DIRECTIONS"]
ATOMS = (4, 1, 1)


def hashes():
    root = Path(gd.__file__).resolve().parent
    paths = {p.relative_to(root.parent).as_posix(): p for p in root.rglob("*.py")}
    for p in [Path(__file__), HERE / "beh2_transport.py", HERE / "beh2_checks.py"]:
        paths[f"examples/{p.name}"] = p
    return {k: sha256(v.read_bytes()).hexdigest() for k, v in sorted(paths.items())}


def orbital_cost():
    """RHF checks only, with the larger basis kept out of the dense FCI solver."""
    from pyscf import gto, scf

    points = [("symmetric", 0)] + [(name, u) for name in DIRECTIONS for u in (-1, 1)]
    out = {}
    for basis in ("sto-3g", "6-31g"):
        energies = []
        for name, u in points:
            atoms = list(zip(ATOMS, T["geometry"](name, u), strict=True))
            mol = gto.M(atom=atoms, basis=basis, unit="Angstrom", spin=0, charge=0, verbose=0)
            mf = scf.RHF(mol)
            mf.conv_tol = 1e-12
            e = mf.kernel()
            if not mf.converged or not np.isfinite(e):
                raise RuntimeError("RHF feasibility check failed")
            energies.append(float(e))
        out[basis] = {**T["dimensions"](mol.nao_nr()), "rhf_energies": energies}
    return out


def solve(name, u):
    return determinant_frame(ATOMS, T["geometry"](name, u), "sto-3g", charge=0, n_states=7)


def spin_check(frame):
    err = CHECK["mixed_spin_check"](frame)
    if not 0 <= err <= 1e-8:
        raise ValueError("mixed-spin check failed")
    return err


def prepare():
    report = {
        "version": gd.__version__,
        "python": platform.python_version(),
        "packages": {k: version(k) for k in ("numpy", "pyscf", "torch", "scipy")},
        "source_sha256": hashes(),
        "train": TRAIN.tolist(),
        "step": T["H"],
        "centers": (T["CENTERS"] / 10 - 1).tolist(),
        "limit": T["LIMIT"],
        "cost": orbital_cost(),
        "paths": {},
    }
    anchor = solve("symmetric", 0)
    report["central_spin_check"] = spin_check(anchor)
    readers = {}
    for name, direction in DIRECTIONS.items():
        frames = [anchor if u == 0 else solve(name, u) for u in TRAIN]
        readers[name] = reader = DeterminantColumnReader(frames, 7)
        spectrum = T["screen"](frames, reader(T["ANCHOR"]))
        e = np.array(spectrum["energies"])
        if name in ("asymmetric", "bend") and not np.allclose(e, e[::-1], atol=1e-8, rtol=0):
            raise ValueError("reflection-related energies disagree")
        report["paths"][name] = {
            "direction": direction,
            "training": spectrum,
            "spin_checks": [spin_check(frames[i]) for i in (0, -1)],
        }
    report["window"] = T["common_window"]([r["training"] for r in report["paths"].values()])
    return report, anchor, readers


def freeze(archive=None):
    """Complete the common state screen and all selections before any test solves."""
    report, anchor, readers = prepare()
    k = report["window"]
    contexts, arrays = {}, {}
    if k is None:
        report.update(states_pass=False, regional_pass=False, pointwise_pass=False)
        return report, anchor, contexts
    for name, row in report["paths"].items():
        reader = readers[name]
        columns = np.stack([reader(i) for i in range(len(TRAIN))], axis=1)
        if reader.pairs != 210:
            raise ValueError("wrong full-pair cost")
        selection, models, ham = T["fit"](columns, row["training"]["energies"], k)
        row.update(selection, pairs=reader.pairs)
        contexts[name] = (models, ham)
        if archive is not None:
            chosen = row["chosen"]
            export = {
                "coefficients": models[chosen].coefficients,
                "hamiltonian": ham,
                "degree": row["models"][chosen]["degree"],
                "intervals": row["models"][chosen]["intervals"],
                "direction": row["direction"],
                "columns": columns,
            }
            arrays.update({name + "_" + key: np.asarray(value) for key, value in export.items()})
    if archive is not None:
        np.savez_compressed(archive, **arrays)
    return report, anchor, contexts


def physical(name, r, t, anchor, k):
    """Generate independent reference losses with a second overlap contraction."""
    frames = [solve(name, u) for u in np.r_[r, t.ravel()]]
    checks = np.stack([determinant_overlap(f, anchor) for f in frames])
    spectrum = T["screen"](frames, checks)
    blocks = []
    delta = 0.0
    for i, right in enumerate(frames[len(r) :]):
        left = frames[i % len(r)]
        block = determinant_overlap(left, right)
        other = CHECK["cross_check"](left, right)
        if not np.allclose(block, other, rtol=0, atol=1e-9):
            raise ValueError("physical cross-geometry overlap disagreement")
        delta = max(delta, float(np.max(abs(block - other))))
        blocks.append(block[:k, :k])
    overlaps = np.array(blocks).reshape(2, len(r), k, k)
    losses = np.maximum(0, 1 - np.sum(overlaps**2, axis=-1))
    directed = np.stack([losses[:, :, 0], np.mean(losses[:, :, 1:], axis=-1)], axis=1)
    return {
        "spectrum": spectrum,
        "overlap_max": delta,
        "overlaps": overlaps.tolist(),
        "directed": directed.tolist(),
        "isolated": T["eligible"](spectrum, k),
    }


def run(*, archive=None, freeze_to=None, train_only=False):
    report, anchor, contexts = freeze(archive)
    if freeze_to is not None:
        freeze_to.write_text(json.dumps(report, allow_nan=False) + "\n", encoding="utf-8")
    if train_only or report["window"] is None:
        return report
    r, t = T["probes"]()
    report.update(sources=r.tolist(), targets=t.tolist())
    for name, row in report["paths"].items():
        models, ham = contexts[name]
        for label, fit in models.items():
            p = T["predict"](fit, T["MODELS"][label], ham, r)
            row["models"][label]["prediction"] = p.tolist()
    for name, row in report["paths"].items():
        row["reference"] = physical(name, r, t, anchor, report["window"])
        T["evaluate"](row)
    paths = report["paths"].values()
    report["states_pass"] = all(x["reference"]["isolated"] for x in paths)
    for key in ("regional_pass", "pointwise_pass"):
        report[key] = report["states_pass"] and all(x[key] for x in paths)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--archive", type=Path, help="Save models and training blocks to NPZ")
    parser.add_argument(
        "--freeze-to", type=Path, help="Write the decision record before evaluating"
    )
    print(json.dumps(run(**vars(parser.parse_args())), allow_nan=False))
