"""Estimate projection loss near either end of a uniform training grid."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .frame_transport import _real
from .transport_stencil import LossStencil, _blocks, training_loss_stencil


def _interpolate(
    band: NDArray[np.float64], distance: int, centers: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Evaluate the local quintic, with column 0 at grid index distance."""
    start = np.clip(np.floor(centers).astype(int) - 2 - distance, 0, band.shape[1] - 6)
    z = centers - distance - start
    nodes = np.arange(6)
    weights = np.ones((len(centers), 6))
    for j in nodes:
        other = nodes != j
        weights[:, other] *= (z[:, None] - j) / (nodes[other] - j)
    samples = band[:, start[:, None] + nodes]
    values = np.sum(samples * weights, axis=-1)
    if values.min() < -1e-12 or values.max() > 1 + 1e-12:
        raise ValueError("interpolated loss outside [0, 1]")
    return np.clip(values, 0, 1)


def boundary_loss_stencil(
    read_pair: Callable[[int, int], ArrayLike],
    n: int,
    *,
    spacing: float,
    step: float,
    blocks: Sequence[Sequence[int]],
    centers: ArrayLike,
) -> LossStencil:
    """Predict symmetric loss at fractional grid indices using only training links.

    Use n >= 10 equally spaced frames and real square overlaps as in
    training_loss_stencil. Supply centers in grid units, with both signed
    displacements of magnitude step / spacing inside [0, n-1]. Each of
    the 2*n-3 distinct first- and second-neighbor pairs is read once.

    For each distance d in {1,2}, interpolate the symmetric loss through
    six consecutive centers beginning at floor(center)-2 clipped to
    [d, n-d-6]. Near the ends this extrapolates the smooth loss in the
    center coordinate. Then extrapolate loss divided by squared step
    linearly in squared step as in training_loss_stencil.

    Return read-only arrays of shape (len(blocks), len(centers)) in the
    input order. These estimates are training proxies with no guaranteed
    boundary accuracy. Invalid data or unphysical losses beyond roundoff
    raise ValueError.
    """
    if not callable(read_pair) or not isinstance(n, Integral) or n < 10:
        raise ValueError("expected a pair reader and at least ten training frames")
    n = int(n)
    if any(isinstance(v, bool) or not isinstance(v, Real) for v in (spacing, step)):
        raise ValueError("expected real scalar spacing and step")
    if not 0 < step <= spacing < np.inf:
        raise ValueError("expected 0 < step <= spacing with finite spacing")
    ratio = float(step) / float(spacing)
    x = _real(centers)
    if x.ndim != 1 or not x.size or x.min() < ratio or x.max() > n - 1 - ratio:
        raise ValueError("expected a center vector with both targets inside the training grid")
    groups = _blocks(blocks)
    # Reuse the interior stencil and keep copies of the two shared links
    # needed to extend the near band one center farther in each direction.
    shared = {}

    def collect(i: int, j: int) -> ArrayLike:
        s = read_pair(i, j)
        if (i, j) in ((1, 2), (n - 3, n - 2)):
            shared[i] = _real(s).copy()
        return s

    interior = training_loss_stencil(collect, n, spacing=spacing, step=step, blocks=groups)

    def extend(i: int, inward: NDArray[np.float64]) -> NDArray[np.float64]:
        outer = _real(read_pair(i, i + 1))
        if outer.shape != inward.shape:
            raise ValueError("expected consistent square overlaps")
        if np.linalg.svd(outer, compute_uv=False)[0] > 1 + 1e-12:
            raise ValueError("training overlap is not a contraction")
        outward = outer.T if i == 0 else outer
        # Each row is a bra at the same center for both orientations.
        values = [np.maximum(1 - np.sum(s**2, axis=1), 0) for s in (inward, outward)]
        loss = (values[0] + values[1]) / 2
        return np.array([loss[group].mean() for group in groups])

    left = extend(0, shared[1])
    right = extend(n - 2, shared[n - 3].T)
    near = _interpolate(np.column_stack((left, interior.near, right)), 1, x)
    far = _interpolate(interior.far, 2, x)
    u = ratio**2
    normalized = near + (1 - u) * (near - 0.25 * far) / 3
    if normalized.min() < -1e-12:
        raise ValueError("negative extrapolated training loss")
    estimate = u * np.maximum(normalized, 0)
    for array in (near, far, estimate):
        array.setflags(write=False)
    return LossStencil(near, far, estimate)
