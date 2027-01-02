"""Paired H3+ paths with identical labeled bond-vector increments.

For t = 0.157 + 2πj/28, set θ = t + 0.26 sin(t+φ), R = b + 0.004 cos(2t+φ)
and z = (c + 0.025 exp(iθ)) exp(iφ). The shift c is 0 or 0.051 Å.
The E-mode translation preserves every bond increment including closure.
It changes both winding and location relative to the seam, so these paths
control for step size without isolating winding as the sole variable.
"""

from __future__ import annotations

import runpy
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

FROZEN = runpy.run_path(str(Path(__file__).with_name("24_h3plus_frozen.py")))
CASES = ((0.858, 0.46), (0.874, -1.07), (0.892, 1.58))
FAMILIES = {"enclosing": 1, "displaced": 0}
PATHS_HASH = "2773e224eb58f579f0fe12596bed08cf22d6c8abc3e86744a05aaea8492664da"
STEP_ATOL = 1e-12


def fresh_paths() -> dict[str, NDArray[np.float64]]:
    """Return six aligned (28, 3, 3) curves in Å, without repeating the first vertex."""
    paths = {}
    t = 0.157 + 2 * np.pi * np.arange(28) / 28
    for bond, phi in CASES:
        theta = t + 0.26 * np.sin(t + phi)
        stretch = bond + 0.004 * np.cos(2 * t + phi)
        for name, offset in (("enclosing", 0.0), ("displaced", 0.051)):
            z = (offset + 0.025 * np.exp(1j * theta)) * np.exp(1j * phi)
            paths[f"{name}-{bond}"] = np.stack(
                [
                    FROZEN["DEV10"]["aligned_triangle"](r, q.real, q.imag)
                    for r, q in zip(stretch, z, strict=True)
                ]
            )
    return paths


def geometry_split() -> tuple[NDArray[np.float64], dict[str, NDArray[np.float64]]]:
    """Return 219 training frames and six test paths in Å, each frame (3, 3).

    Raise ValueError on leakage, a changed split, incorrect winding or unmatched
    bond increments. All checks use coordinates alone.
    """
    train, previous = FROZEN["D"]["split_geometries"]()
    old = np.concatenate(
        [
            train,
            *previous["original"].values(),
            *previous["new"].values(),
            *FROZEN["SPARSE"]["fresh_paths"]().values(),
            *FROZEN["fresh_paths"]().values(),  # 112 vertices include both coarser meshes.
        ]
    )
    paths = fresh_paths()
    expected = [f"{name}-{bond}" for bond, _ in CASES for name in FAMILIES]
    if list(paths) != expected or any(x.shape != (28, 3, 3) for x in paths.values()):
        raise ValueError("changed matched paths or vertex counts")
    test = np.concatenate(list(paths.values()))
    keys = FROZEN["DEV10"]["geometry_keys"]
    if len(keys(test)) != len(test) or keys(test) & keys(old):
        raise ValueError("duplicate or leaked test shape")
    for bond, _ in CASES:
        steps = []
        for name, turns in FAMILIES.items():
            xyz = paths[f"{name}-{bond}"]
            if FROZEN["winding"](xyz) != turns:
                raise ValueError("incorrect matched path winding")
            lengths = FROZEN["bonds"](xyz)
            steps.append(np.roll(lengths, -1, axis=0) - lengths)
        if not np.allclose(steps[0], steps[1], atol=STEP_ATOL, rtol=0):
            raise ValueError("unmatched labeled bond increments")
    fingerprint = FROZEN["fingerprint"]
    if fingerprint(train) != FROZEN["TRAIN_HASH"] or fingerprint(test) != PATHS_HASH:
        raise ValueError("changed training or test geometry")
    return train, paths
