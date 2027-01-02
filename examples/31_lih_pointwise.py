"""Supplementary pointwise LiH comparison. Fixed designs from DEV19_POINTWISE.md."""

import argparse
import json
import runpy
from hashlib import sha256
from pathlib import Path

import numpy as np

import generaldia as gd
from generaldia.electronic_structure.determinant_overlaps import DeterminantColumnReader

HERE = Path(__file__).resolve().parent
B = runpy.run_path(str(HERE / "30_lih_boundaries.py"))
F, P, D, R = B["F"], B["P"], B["D"], B["R"]
DESIGNS = {
    "sto-3g": ((6, 7, 0), (7, 7, 0), (7, 9, 0), (7, 5, 5)),
    "6-31g": ((10, 13, 0), (13, 13, 0), (13, 5, 9), (14, 15, 0), (14, 3, 13)),
}


def probes():
    main, targets, _ = R["probes"]()
    old = np.r_[R["previous_lengths"](), main, targets.ravel()]
    left = np.linspace(0.4801, 2.5001, 12)
    indices = np.r_[left, np.linspace(2.7197, 37.2803, 32), 40 - left[::-1]]
    r = 1.35 + 0.0125 * indices
    t = r + np.array([[[-0.006], [0.006]]])
    new = np.r_[r, t.ravel()]
    prior_centers = 1.35 + 0.0125 * R["score_centers"]()
    if (
        np.unique(np.r_[old, new].round(9)).size != 677
        or np.intersect1d(new.round(9), prior_centers.round(9)).size
        or new.min() <= 1.35
        or new.max() >= 1.85
    ):
        raise ValueError("duplicate or invalid replication probe")
    return r, t


def freeze(basis, r, arrays):
    train = D["split"]()[0]
    frames = D["solve"](basis, train)
    e = D["spectrum"](frames)
    reader = DeterminantColumnReader(frames, 4)
    ham = P["hamiltonian"](train, np.array(e["energies_hartree"]), reader(20))
    count = max(m for m, _, _ in DESIGNS[basis])
    design = gd.acquire_frame_landmarks(
        P["chart"](train, 5)[0],
        reader,
        anchors=(20,),
        cutoffs=(2, 4),
        min_landmarks=count,
        max_landmarks=count,
    )
    index = np.linspace(0.48, 39.52, 4097)
    dense = 1.35 + 0.0125 * index
    proxy = F["proxy"](reader, index).estimate
    if reader.pairs != F["ledger"](design.indices, True)["total"] or proxy.min() <= 0:
        raise ValueError("incorrect measurement count or undefined proxy")
    c = P["states"](ham, r)
    center = P["states"](ham, dense)
    records = []
    for m, d, k in DESIGNS[basis]:
        ids = design.indices[:m]
        spec = (d, k)
        x = F["features"](train, spec)[0]
        fit = gd.fit_frame_transport(x, design.columns[:, :m], ids, 20)
        p = F["predict"](fit, spec, c, r)
        profile = F["predict"](fit, spec, center, dense)
        worst = np.max(abs(profile - proxy) / proxy, axis=(0, 1))
        label = f"m{m}_d{d}_k{k}"
        if arrays is not None:
            for key, v in {
                "coefficients": fit.coefficients,
                "hamiltonian": ham,
                "indices": ids,
                "degree": d,
                "intervals": k,
            }.items():
                arrays[f"{basis}_{label}_{key}"] = np.asarray(v)
        records.append(
            {
                "label": label,
                "count": m,
                **F["describe"](spec),
                "pairs": F["ledger"](ids, True)["total"],
                "prediction": p.tolist(),
                "proxy_peak": float(worst.max()),
                "proxy_length": float(dense[worst.argmax()]),
                "proxy_profile": worst.tolist(),
            }
        )
    return {"order": list(design.indices), "models": records, "spectrum": e}


def run(*, archive=None, predict_only=False):
    r, t = probes()
    arrays = {} if archive is not None else None
    rows = {basis: freeze(basis, r, arrays) for basis in DESIGNS}
    hashes = {
        **B["hashes"](),
        f"examples/{Path(__file__).name}": sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    out = {
        "sources": r.tolist(),
        "targets": t[0].tolist(),
        "results": rows,
        "source_sha256": hashes,
    }
    if archive is not None:
        np.savez_compressed(archive, **arrays)
    if predict_only:
        return out
    for basis, q in rows.items():
        ref = P["physical"](basis, r, t)
        y = np.mean(ref["directed"][0], axis=0)
        if not np.isfinite(y).all() or y.min() <= 0:
            raise ValueError("invalid reference")
        q["reference"] = ref
        for model in q["models"]:
            err = abs(np.array(model["prediction"]) - y) / y
            by_source = err.max(axis=(0, 1))
            model.update(
                peak=float(err.max()),
                length=float(r[by_source.argmax()]),
                misses=int(np.sum(by_source >= F["LIMIT"])),
                passed=bool(err.max() < F["LIMIT"]),
            )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--predict-only", action="store_true")
    print(json.dumps(run(**vars(parser.parse_args())), allow_nan=False))
