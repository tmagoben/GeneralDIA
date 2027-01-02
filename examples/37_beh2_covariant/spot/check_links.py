"""Check signed BeH2 links by solving directly at the two ends of each edge."""

import argparse
import csv
import os
import sys
from functools import lru_cache
from itertools import product
from pathlib import Path

if __name__ == "__main__":
    for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[var] = "1"

import numpy as np
from pyscf import fci, gto
from scipy.linalg import orthogonal_procrustes

HERE = Path(__file__).resolve().parent


def overlap(left, right):
    """Compute each signed CI overlap via PySCF, including the moving orbital bases."""
    _, b, c, mol = left
    _, d, f, other = right
    s = c.T @ gto.intor_cross("int1e_ovlp", mol, other) @ f
    return np.array([[fci.addons.overlap(x, y, 7, (3, 3), s=s) for y in d] for x in b])


def direct_solver(solve):
    def roots(point):
        e, b, c, mol, _ = solve(*point, n=6)
        return e[:4], b[:4], c, mol

    reference = roots((1.8, 0.0, 0.0))

    @lru_cache(maxsize=96)
    def frame(point):
        node = roots(point)
        e, b, c, mol = node
        w = overlap(reference, node)
        # Remove arbitrary signs of both spectators and arbitrary mixing of the pair.
        o = np.diag(np.sign(w.diagonal()))
        o[2:, 2:], _ = orthogonal_procrustes(np.eye(2), w[2:, 2:])
        if min(*abs(w.diagonal()[:2]), np.linalg.svd(w[2:, 2:], compute_uv=False)[-1]) < 1e-6:
            raise ValueError(f"Reference frame is ambiguous at {point}")
        return o @ np.diag(e) @ o.T, np.einsum("ij,jkl->ikl", o, b), c, mol

    return frame


def probes(grids):
    """Return forward edge starts and directions, including both sides of each plane."""
    u, v, a = grids
    groups = {}

    def add(group, point, axis, mirror=True):
        p = [int(abs(g - x).argmin()) for g, x in zip(grids, point, strict=True)]
        for rv, ra in product(range(2 if mirror else 1), repeat=2):
            i, j, k = p
            if rv:
                j = len(v) - 1 - j - (axis == 1)
            if ra:
                k = len(a) - 1 - k - (axis == 2)
            groups.setdefault(group, set()).add(((i, j, k), axis))

    for axis in range(3):
        add("calibration", (1.68, 0.12, 0.12), axis, mirror=False)
        add("launch", (1.68, 0.06, 0.06), axis)
        add("off_axis", (1.92, 0.24, 0.18), axis)
    # Each u edge straddles a dev24 crossing on the linear cut.
    for z, crossing in [(0.0, 1.821030), (0.12, 1.817488)]:
        add("seam", (u[np.searchsorted(u, crossing) - 1], 0.0, z), 0)
    for x in (0.0, 0.12):
        add("v_plane", (1.8, 0.0, x), 1)
        add("a_plane", (1.8, x, 0.0), 2)
    return groups


def check(m, fields, frame):
    u, v, a, h, *links = fields(m)
    grids = u, v, a

    def node(idx):
        return frame(tuple(g[i] for g, i in zip(grids, idx, strict=True)))

    def sample(edge):
        p, axis = edge
        q = tuple(i + (d == axis) for d, i in enumerate(p))
        x, y = node(p), node(q)
        return links[axis][p], overlap(x, y), np.stack([h[p], h[q]]), np.stack([x[0], y[0]])

    groups = probes(grids)
    anchors = [sample(edge) for edge in sorted(groups.pop("calibration"))]
    # A different eigensolver can flip reference vectors. Fix one convention per
    # archive on the positive calibration edges, never at individual test nodes.
    choices = []
    for pattern in product((1, -1), repeat=3):
        signs = (1, *pattern)
        mask = np.outer(signs, signs)
        error = max(np.max(abs(s - mask * direct)) for s, direct, _, _ in anchors)
        choices.append((error, signs))
    (best, signs), (runner_up, _) = sorted(choices)[:2]
    if not best < 1e-9 < runner_up:
        raise ValueError(f"Could not identify unique reference signs for m={m}")
    mask = np.outer(signs, signs)
    print(f"m={m}, reference signs {signs}, calibration {best:.2e}, next {runner_up:.2e}")
    for group, edges in groups.items():
        errors, controls = [], []
        for edge in sorted(edges):
            s, direct, potential, expected = sample(edge)
            ds = abs(s - mask * direct)
            dh = abs(potential - mask * expected)
            if not (ds.max() < 1e-9 and dh.max() < 1e-9):
                raise ValueError(f"Mismatch at m={m}, {group}, {edge}: {ds.max()}, {dh.max()}")
            if group == "seam" and not np.prod(expected[:, 2, 2] - expected[:, 3, 3]) < 0:
                raise ValueError(f"Missing crossing at {edge}")
            p, axis = edge
            if group.endswith("_plane") and grids[axis][p[axis]] < 0:
                # Would the sampled reflected edges detect reversed endpoints or
                # an incorrect parity for the spectator odd in both coordinates?
                wrong = np.diag([1, -1, 1, 1])
                target = mask * direct
                controls.append([abs(s.T - target).max(), abs(wrong @ s @ wrong - target).max()])
            errors.append([dh.max(), ds.max(), max(ds[:2, :].max(), ds[:, :2].max())])
        if controls:
            rev, odd = np.max(controls, axis=0)
            if min(rev, odd) < 1e-6:
                raise ValueError(f"Insensitive negative controls for {group}")
            print(f"{group} controls, reversed {rev:.2e}, wrong spectator parity {odd:.2e}")
        yield (m, group, len(edges), *[f"{x:.6e}" for x in np.max(errors, axis=0)])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, default=HERE.parents[1] / "36_beh2_asymmetry")
    cli.add_argument("--source", type=Path, default=HERE.parent)
    cli.add_argument("--out", type=Path, default=HERE / "outputs" / "checks.csv")
    args = cli.parse_args()
    sys.path[:0] = [str(args.base.resolve()), str(args.source.resolve())]
    from build_volume import solve
    from run import fields

    frame = direct_solver(solve)
    rows = [row for m in (2, 3) for row in check(m, fields, frame)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["m", "group", "links", "max_h_Eh", "max_link", "max_spectator_link"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
