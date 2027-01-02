"""Check coverage, contraction and transport around elementary faces."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from run import DATA, EV, OUT, prepare


def shifted(x, axis, offset):
    sel = [slice(None)] * 3
    sel[axis] = slice(1, None) if offset else slice(None, -1)
    return x[tuple(sel)]


def diagnostics(f, n):
    # The symmetry extensions are orthogonal, so positive-sector singular values
    # and face defects suffice. A face is wholly on one side of each symmetry plane.
    rot = []
    sv = {}
    for key in ("su", "sv", "sa"):
        left, s, right = np.linalg.svd(f[key][..., -n:, -n:])
        if s.min() < 1.0e-6 or s.max() > 1 + 1.0e-10:
            raise ValueError("Rank or contraction failure")
        sv[key] = [float(s.min()), float(s.max())]
        rot.append(left @ right)
    loops = {}
    for x, y in combinations(range(3), 2):
        xy = shifted(rot[x], y, False) @ shifted(rot[y], x, True)
        yx = shifted(rot[y], x, False) @ shifted(rot[x], y, True)
        d = np.linalg.norm(xy - yx, axis=(-1, -2)) / np.sqrt(n)
        loops["uva"[x] + "uva"[y]] = dict(
            max_defect=float(d.max()), rms_defect=float(np.mean(d * d) ** 0.5)
        )
    return dict(singular_ranges=sv, faces=loops)


def scan(folder, m):
    with np.load(folder / f"links{m}.npz") as f:
        e = np.linalg.eigvalsh(f["h"])
        info = dict(
            nodes=int(e[..., 0].size),
            min_reference=float(f["sigma"].min()),
            max_residual_Eh=float(f["res"].max()),
            min_gap_34_eV=float(f["gap"].min() * EV),
            min_gap_12_eV=float((e[..., 2] - e[..., 1]).min() * EV),
            min_gap_01_eV=float((e[..., 1] - e[..., 0]).min() * EV),
        )
        for n in (2, 3, 4):
            info[str(n)] = diagnostics(f, n)
    for case in ("coarse_pair", "coarse") if m == 2 else ("pair", "three", "main"):
        p, *_ = prepare(case, folder)
        w = np.linalg.eigvalsh(p.g) * EV
        if w.min() < -1e-9:
            raise ValueError("Indefinite metric")
        info[str(p.shape[-1])]["metric_range_eV"] = [float(w.min()), float(w.max())]
        del p
    return info


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=DATA)
    cli.add_argument("--out", type=Path, default=OUT / "geometry.json")
    args = cli.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({str(m): scan(args.data, m) for m in (2, 3)}, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
