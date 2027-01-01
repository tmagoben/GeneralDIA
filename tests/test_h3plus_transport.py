"""Learned links against an explicit moving subspace in a known ambient space."""

import runpy
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from generaldia.h3plus_transport import fit_transport

ALIGNED = runpy.run_path(str(Path(__file__).parents[1] / "examples/20_h3plus_mixing.py"))[
    "aligned_triangle"
]
GRID = list(product((-1, 0, 1), (-1, 0, 0.5, 1), (-1, 0, 0.5, 1)))
ANCHOR = GRID.index((0, 0, 0))
UNSEEN = [(-0.4, 0.8, 0.3), (0.33, -0.4, 0.8), (0.7, 0.1, -0.9), (-0.1, 0.35, 0.55)]


def positions(points):
    return np.stack([ALIGNED(0.875 + 0.025 * t, 0.05 * x, 0.05 * y) for t, x, y in points])


def polar(a):
    u, _, vt = np.linalg.svd(a, full_matrices=False)
    return u @ vt


def moving_frames(k):
    # Orthogonalize [I; B] at each training point. The upper block stays
    # positive symmetric, so polar alignment to the central anchor is trivial.
    frame = np.zeros((len(GRID), k + 2, k))
    frame[:, :k] = np.eye(k)
    t, x, y = np.array(GRID).T
    frame[:, k, 0] = 0.23 * x
    frame[:, k, 1] = 0.19 * y
    frame[:, k + 1, 1] = 0.17 * x * y
    frame[:, k + 1, -1] = 0.22 * t
    return polar(frame)


def gram(frames):
    return frames[:, None].swapaxes(-1, -2) @ frames[None]


def explicit_prediction(frames):
    # Regress Cartesian components directly in the known (K+2)-dimensional space.
    def design(points):
        terms = np.polynomial.polynomial.polyvander3d(*np.array(points).T, [2, 3, 3])
        return terms[:, [j + m <= 3 for _, j, m in product(range(3), range(4), range(4))]]

    weights = design(UNSEEN) @ np.linalg.pinv(design(GRID))
    return polar(np.einsum("ij,jab->iab", weights, frames))


@pytest.mark.parametrize("k", [3, 6])
def test_links_match_explicit_projection_and_close_in_both_directions(k):
    raw = moving_frames(k)
    expected = explicit_prediction(raw)
    xyz = positions(UNSEEN)
    model = fit_transport(positions(GRID), gram(raw), ANCHOR)
    frame = model.frames(xyz)
    assert frame.ndim == 3 and frame.shape[::2] == (len(xyz), k)
    np.testing.assert_allclose(gram(frame), gram(expected), atol=2e-11, rtol=0)
    following = np.roll(xyz, -1, axis=0)
    links = model.links(xyz, following)
    physical = expected.swapaxes(1, 2) @ np.roll(expected, -1, axis=0)
    assert np.max(np.abs(physical - physical.swapaxes(1, 2))) > 1e-3
    np.testing.assert_allclose(links, physical, atol=2e-11, rtol=0)
    np.testing.assert_allclose(
        model.links(following, xyz), physical.swapaxes(1, 2), atol=2e-11, rtol=0
    )
    s = np.linalg.svd(links, compute_uv=False)
    assert s.max() <= 1 + 1e-12 and s.min() < 0.98
    n = len(xyz)
    all_links = model.links(np.repeat(xyz, n, axis=0), np.tile(xyz, (n, 1, 1)))
    blocks = all_links.reshape(n, n, k, k)
    np.testing.assert_allclose(blocks, gram(expected), atol=2e-11, rtol=0)
    assert np.linalg.eigvalsh(blocks.transpose(0, 2, 1, 3).reshape(n * k, n * k)).min() > -1e-11


@pytest.mark.parametrize("k", [3, 6])
def test_independent_local_gauges_leave_only_anchor_conjugation(k):
    raw = moving_frames(k)
    gauges = np.linalg.qr(np.random.default_rng(52).normal(size=(len(raw), k, k)))[0]
    gauges[::2, :, 0] *= -1
    xyz = positions(UNSEEN)
    reference = gram(explicit_prediction(raw))
    for change in (np.eye(k), gauges[ANCHOR].copy()):
        gauges[ANCHOR] = change
        model = fit_transport(positions(GRID), gram(raw @ gauges), ANCHOR)
        np.testing.assert_allclose(
            gram(model.frames(xyz)), change.T @ reference @ change, rtol=0, atol=2e-11
        )


def test_reject_pairwise_contractions_that_violate_global_positivity():
    n = len(GRID)
    blocks = (0.95 + 0.05 * np.eye(n))[:, :, None, None] * np.eye(3)
    blocks[1, 2] = blocks[2, 1] = 0.25 * np.eye(3)
    # Both frames overlap the anchor by 0.95, which precludes a mutual overlap of 0.25.
    assert np.linalg.eigvalsh(blocks[:, :, 0, 0]).min() < -0.5
    with pytest.raises(ValueError):
        fit_transport(positions(GRID), blocks, ANCHOR)


def test_reject_invalid_labels_anchor_and_alignment():
    xyz = positions(GRID)
    blocks = gram(moving_frames(3))
    skew = blocks.copy()
    skew[0, 2, 0, 1] += 0.01
    weak = (0.84 + 0.16 * np.eye(len(xyz)))[:, :, None, None] * np.eye(3)
    for invalid in (
        blocks[:-1],
        blocks[..., :2, :2],
        blocks.astype(complex),
        blocks * np.nan,
        0.99 * blocks,
        skew,
        weak,
    ):
        with pytest.raises(ValueError):
            fit_transport(xyz, invalid, ANCHOR)
    for anchor in (-1, len(xyz), True, 1.0):
        with pytest.raises(ValueError):
            fit_transport(xyz, blocks, anchor)
    with pytest.raises(ValueError):
        fit_transport(xyz[:32], blocks[:32, :32], ANCHOR)
    model = fit_transport(xyz, blocks, ANCHOR)
    with pytest.raises(ValueError):
        model.links(xyz[:1], xyz[:2])


def test_orthogonalization_rejects_a_collapsed_extrapolated_frame():
    # With t = -1, 0, 1 the first state follows a unit circle in (0, 3).
    # Its quadratic extrapolation to t=4 has weights (6, -15, 10) and vanishes.
    raw = np.broadcast_to(np.eye(4, 3), (len(GRID), 4, 3)).copy()
    t = np.array(GRID)[:, 0]
    for endpoint, cosine in ((-1, 161 / 180), (1, 289 / 300)):
        raw[t == endpoint, 0, 0] = cosine
        raw[t == endpoint, 3, 0] = endpoint * np.sqrt(1 - cosine**2)
    fit = fit_transport(positions(GRID), gram(raw), ANCHOR)
    with pytest.raises(ValueError, match="predicted frame"):
        fit.frames(positions([(4, 0, 0)]))
