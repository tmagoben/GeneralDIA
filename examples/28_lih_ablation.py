"""Diagnose LiH transport error with a fixed Hamiltonian and fresh probe lengths."""

import json
import runpy
from hashlib import sha256
from pathlib import Path

import numpy as np

import generaldia as gd
from generaldia.electronic_structure.determinant_overlaps import (
    DeterminantColumnReader,
    determinant_overlap,
)

D = runpy.run_path(str(Path(__file__).with_name("27_lih_transport.py")))
STEP = 0.006


def probes():
    train, previous = D["split"]()
    r = 1.35 + 0.0125 * (1.67 + 3 * np.arange(12))
    batch = np.stack([r, r - STEP, r + STEP])
    all_r = np.concatenate([train, batch.ravel(), *[x.ravel() for x in previous.values()]])
    if (
        len(np.unique(all_r.round(9))) != 245
        or batch.min() <= train.min()
        or batch.max() >= train.max()
    ):
        raise ValueError("non-independent diagnostic lengths")
    return train, batch


def chart(r, degree):
    xyz = r[:, None, None] * D["AXIS"]
    return gd.diatomic_features(
        xyz, np.broadcast_to(D["AXIS"], xyz.shape), center=1.6, scale=0.25, degree=degree
    )


def forecast(train, batch, basis):
    frames = D["solve"](basis, train)
    energies = np.array(D["spectrum"](frames)["energies_hartree"])[:, :4]
    reader = DeterminantColumnReader(frames, 4)
    x = D["chart"](train)[0]
    design = gd.acquire_frame_landmarks(x, reader, anchors=(20,), cutoffs=(2, 4))
    if not design.satisfied:
        raise ValueError("adaptive design incomplete")
    # One fixed degree-five Hamiltonian across all four comparisons.
    u, _, vt = np.linalg.svd(design.columns[:, 0].swapaxes(1, 2))
    q = u @ vt
    h = (q * energies[:, None, :]) @ q.swapaxes(1, 2)
    coeff = np.linalg.lstsq(x, h.reshape(len(train), -1), rcond=None)[0]
    h0 = (D["chart"](batch[0])[0] @ coeff).reshape(-1, 4, 4)
    e, c = np.linalg.eigh((h0 + h0.swapaxes(1, 2)) / 2)
    if np.diff(e, axis=1)[:, :2].min() <= 1e-3:
        raise ValueError("unresolved predicted states")
    rows = {}
    for mode, ids in [("adaptive", design.indices), ("dense", tuple(range(len(train))))]:
        cols = np.stack([reader(i) for i in ids], axis=1)
        for degree in (5, 9):
            model = gd.fit_frame_transport(chart(train, degree)[0], cols, ids, 20)
            x0, dx = chart(batch[0], degree)
            source = model.frames(x0)
            target = model.frames(chart(batch[1:].ravel(), degree)[0]).reshape(2, *source.shape)
            pred = {}
            for label in ("ground_4", "pair_4"):
                states = c[:, :, D["CHANNELS"][label][1]]
                psi = source @ states
                diff = psi - target @ (target.swapaxes(-1, -2) @ psi)
                pred[label] = {
                    "derivative": (STEP**2 * model.subspace_loss_rate(x0, dx, states)).tolist(),
                    "finite": np.mean(np.sum(diff**2, axis=-2), axis=(0, 2)).tolist(),
                }
            rows[f"{mode}_{degree}"] = {
                "pairs": reader.pairs,
                "rank": model.coefficients.shape[1],
                "predictions": pred,
            }
    return {"indices": design.indices, "models": rows}


def run():
    train, batch = probes()
    rows = {b: forecast(train, batch, b) for b in D["BASES"]}
    for basis, row in rows.items():
        ref = D["solve"](basis, batch.ravel())
        D["spectrum"](ref)
        n = len(batch[0])
        pairs = [(ref[i % n], f) for i, f in enumerate(ref[n:])]
        s = np.stack([determinant_overlap(a, b)[:4, :4] for a, b in pairs])
        other = np.stack([D["CHECKS"]["cross_check"](a, b) for a, b in pairs])
        row["overlap_max_abs"] = float(np.max(abs(s - other)))
        if not np.allclose(s, other, atol=1e-9, rtol=0):
            raise ValueError("overlap mismatch")
        losses = D["losses"](s.reshape(2, n, 4, 4))
        row["reference"] = {
            key: np.mean(losses[key], axis=0).tolist() for key in ("ground_4", "pair_4")
        }
        for model in row["models"].values():
            model["relative_l1"] = {
                label: {
                    key: float(np.sum(abs(np.array(pred) - truth)) / sum(truth))
                    for key, pred in model["predictions"][label].items()
                }
                for label, truth in row["reference"].items()
            }
    return {
        "lengths_angstrom": batch.tolist(),
        "results": rows,
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
