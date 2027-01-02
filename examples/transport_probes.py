"""Geometry-only training sets and signed steps from docs/DEV16_PROTOCOL.md."""

from __future__ import annotations

import runpy
from pathlib import Path

import numpy as np

MATCHED = runpy.run_path(str(Path(__file__).with_name("h3plus_matched_paths.py")))
FROZEN = MATCHED["FROZEN"]
CENTERS = {"H2": 0.74, "HeH+": 0.80}
STEPS = (0.012, 0.006, 0.003)
SIGNED = np.outer(STEPS, (-1, 1))


def _triangles():
    theta = 0.231 + 2 * np.pi * np.arange(12) / 12
    r = 0.875 + 0.012 * np.sin(theta + 0.4)
    z = (0.043 + 0.011 * np.cos(3 * theta)) * np.exp(1j * theta)
    modes = np.column_stack((np.sqrt(3) * r, z.real, z.imag))
    phi = 2 * theta + 0.4
    direction = np.column_stack((0.35 * np.cos(theta), np.cos(phi), np.sin(phi)))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)

    def aligned(points):
        triangle = FROZEN["DEV10"]["aligned_triangle"]
        return np.stack([triangle(t / np.sqrt(3), x, y) for t, x, y in points])

    source = aligned(modes)
    targets = np.stack([[aligned(modes + h * direction) for h in pair] for pair in SIGNED])
    # The bond path is linear. Invert its Jacobian at the source, discarding
    # rigid motions since they have zero derivative in the feature chart.
    basis = np.array([[1, 1, 1], [2, -1, -1], [0, 1, -1]])
    rates = direction @ (basis / np.sqrt([[3], [6], [2]]))
    incidence = np.array([[1, -1, 0], [1, 0, -1], [0, 1, -1]])
    edges = incidence @ source
    unit = edges / np.linalg.norm(edges, axis=-1, keepdims=True)
    jac = (incidence[None, :, :, None] * unit[:, :, None, :]).reshape(12, 3, 9)
    velocity = (np.linalg.pinv(jac) @ rates[..., None]).reshape(source.shape)
    return source, velocity, targets


def _keys(xyz):
    i, j = np.triu_indices(xyz.shape[1], 1)
    bonds = np.linalg.norm(xyz[:, i] - xyz[:, j], axis=-1)
    return {tuple(row) for row in np.sort(bonds, axis=1).round(9)}


def split(name):
    """Return train, source, velocity and targets for H3+, H2 or HeH+.

    Coordinates are in Å and velocity gives unit speed in labeled bond space.
    Targets have axes (step, sign, source, atom, Cartesian) in STEPS order,
    negative sign first. Reject duplicate or previously seen probe shapes.
    """
    if name == "H3+":
        train, earlier = FROZEN["D"]["split_geometries"]()
        previous = [
            train,
            *earlier["original"].values(),
            *earlier["new"].values(),
            *FROZEN["SPARSE"]["fresh_paths"]().values(),
            *FROZEN["fresh_paths"]().values(),
            *MATCHED["fresh_paths"]().values(),
        ]
        source, velocity, targets = _triangles()
    elif name in CENTERS:
        b = CENTERS[name]
        axis = np.array([[0, 0, -0.5], [0, 0, 0.5]])
        train = np.linspace(b - 0.15, b + 0.15, 41)[:, None, None] * axis
        previous = [train]
        source = (b + (np.arange(12) - 5.36) * 0.01734)[:, None, None] * axis
        velocity = np.broadcast_to(axis, source.shape).copy()
        targets = source + SIGNED[..., None, None, None] * velocity
    else:
        raise ValueError(f"unsupported molecule {name!r}")
    probes = np.concatenate([source, targets.reshape(-1, *source.shape[1:])])
    keys = _keys(probes)
    if len(keys) != len(probes) or keys & _keys(np.concatenate(previous)):
        raise ValueError("duplicate or leaked probe shape")
    return train, source, velocity, targets
