"""Real block Nyström transport and directional leakage in a supplied feature chart."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

MIN_SINGULAR = 0.85
RANK_RTOL = 1e-10
_TOL = 1e-9


def _indices(indices: Sequence[int], n: int) -> list[int]:
    try:
        ids = list(indices)
    except TypeError as exc:
        raise ValueError("expected a sequence of landmark indices") from exc
    if not ids or any(type(i) is not int or not 0 <= i < n for i in ids):
        raise ValueError("expected nonempty in-range integer landmark indices")
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate landmark")
    return ids


def _real(data: ArrayLike) -> NDArray[np.float64]:
    array = np.asarray(data)
    if array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise ValueError("expected finite real data")
    return array.astype(np.float64, copy=False)


def _nystrom(
    columns: NDArray[np.float64], ids: list[int]
) -> tuple[NDArray[np.float64], int, float]:
    """Validate the landmark Gram and compute its truncated projection coordinates."""
    n, m, k, _ = columns.shape
    cross = columns.transpose(0, 2, 1, 3).reshape(n * k, m * k)
    w = cross.reshape(n, k, m * k)[ids].reshape(m * k, m * k)
    if not np.allclose(w, w.T, atol=_TOL, rtol=0):
        raise ValueError("landmark overlaps violate reciprocity")
    ev, vectors = np.linalg.eigh((w + w.T) / 2)
    if ev[0] < -_TOL:
        raise ValueError("landmark Gram matrix is not positive semidefinite")
    keep = ev > RANK_RTOL * ev[-1]
    # Null columns in W must be null throughout C. For a small but nonzero
    # eigenvalue lambda, a unit frame may have norm up to sqrt(lambda).
    if not keep.all():
        dropped = (cross @ vectors[:, ~keep]).reshape(n, k, -1)
        if np.any(np.sum(dropped**2, axis=1) > np.maximum(ev[~keep], 0) + _TOL):
            raise ValueError("incompatible projection onto discarded landmark directions")
    # Check the Schur complement for each observed frame jointly with W.
    # This accounts for weak directions *together*, even if later truncated.
    # The shift never enters the fitted coefficients.
    rotated = cross @ vectors
    shifted = rotated / np.sqrt(np.maximum(ev, 0) + _TOL)
    if np.linalg.svd(shifted.reshape(n, k, -1), compute_uv=False).max() > 1 + 1e-7:
        raise ValueError("observations incompatible with unit frame norms")
    b = rotated[:, keep] / np.sqrt(ev[keep])
    # The shift can mask excessive norm in a weak but retained direction.
    # Check the actual unshifted projection before fitting any polynomial.
    rows = b.reshape(n, k, -1)
    if np.linalg.eigvalsh(np.eye(k) - rows @ rows.swapaxes(1, 2)).min() < -1e-8:
        raise ValueError("negative projection residual beyond numerical tolerance")
    return b, int(keep.sum()), float(ev[-1] / ev[keep][0])


def _features(features: ArrayLike) -> NDArray[np.float64]:
    x = _real(features)
    if x.ndim != 2 or min(x.shape) == 0:
        raise ValueError("expected a nonempty feature matrix")
    if np.linalg.matrix_rank(x) != x.shape[1]:
        raise ValueError("rank-deficient training geometry design")
    return x


@dataclass(frozen=True)
class FrameTransport:
    """Polynomial or other linear-in-feature frame fit for one molecular system.

    Coefficients have shape (P,D,K) for P features, D auxiliary dimensions
    and K retained states. Use one fitted model per chart, basis and cutoff.
    State vectors are expressed in this fit's anchor coordinates.
    """

    coefficients: NDArray[np.float64]
    retained_condition: float
    minimum_anchor_singular: float

    def __post_init__(self) -> None:
        coeff = _real(self.coefficients).copy()
        if coeff.ndim != 3 or min(coeff.shape) == 0 or coeff.shape[1] < coeff.shape[2]:
            raise ValueError("expected nonempty (P,D,K) coefficients with D >= K")
        if not np.isfinite(self.retained_condition) or self.retained_condition < 1:
            raise ValueError("invalid retained condition")
        if not MIN_SINGULAR <= self.minimum_anchor_singular <= 1 + _TOL:
            raise ValueError("invalid anchor singular value")
        coeff.setflags(write=False)
        object.__setattr__(self, "coefficients", coeff)

    def _raw(self, features: ArrayLike) -> NDArray[np.float64]:
        x = _real(features)
        if x.ndim != 2 or not len(x) or x.shape[1] != len(self.coefficients):
            raise ValueError("expected matching (N,P) features")
        return np.tensordot(x, self.coefficients, axes=1)

    def _polar(self, features: ArrayLike):
        u, s, vt = np.linalg.svd(self._raw(features), full_matrices=False)
        if s.min() < MIN_SINGULAR:
            raise ValueError("poorly conditioned predicted frame")
        return u @ vt, s, vt

    def frames(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return (N,D,K) orthonormal frames at (N,P) features.

        Raise ValueError for invalid features or a poorly conditioned frame.
        """
        return self._polar(features)[0]

    def loss_rate(
        self, features: ArrayLike, tangent: ArrayLike, states: ArrayLike
    ) -> NDArray[np.float64]:
        """Return the quadratic projection-loss coefficient for N real source states.

        Supply dimensionless (N,P) features X, their (N,P) derivative dX/ds,
        and unit vectors (N,K) in the source anchor frame. The result has
        units 1/s², e.g. Å⁻² for an angstrom step. Only motion normal to
        the retained space contributes. Raise ValueError for inconsistent
        inputs, nonunit vectors or rank loss.
        """
        c = _real(states)
        if c.ndim != 2:
            raise ValueError("expected source states of shape (N,K)")
        return self.subspace_loss_rate(features, tangent, c[..., None])

    def subspace_loss_rate(
        self, features: ArrayLike, tangent: ArrayLike, states: ArrayLike
    ) -> NDArray[np.float64]:
        """Return mean loss per member of an equally populated source subspace.

        Use (N,P) features and tangents as in loss_rate. Supply orthonormal
        columns of shape (N,K,B) in the anchor coordinates, with B the block
        size. The result in inverse squared path units is independent of
        orthogonal rotations inside the source block. The target contains
        all K states. Invalid dimensions or nonorthogonal states raise ValueError.
        """
        frame, sigma, vt = self._polar(features)
        d_raw = self._raw(tangent)
        c = _real(states)
        if (
            d_raw.shape != frame.shape
            or c.ndim != 3
            or c.shape[:2] != (len(frame), frame.shape[2])
            or not 1 <= c.shape[2] <= c.shape[1]
        ):
            raise ValueError("expected paired feature tangents and source states")
        size = c.shape[2]
        if not np.allclose(c.swapaxes(1, 2) @ c, np.eye(size), atol=2e-10, rtol=0):
            raise ValueError("expected orthonormal source states")
        # A = F H. Projecting dA kills F dH and avoids singular-value gap denominators.
        inv_c = vt.swapaxes(1, 2) @ ((vt @ c) / sigma[:, :, None])
        velocity = d_raw @ inv_c
        normal = velocity - frame @ (frame.swapaxes(1, 2) @ velocity)
        return np.sum(normal**2, axis=(1, 2)) / size


def fit_frame_transport(
    features: ArrayLike, columns: ArrayLike, landmarks: Sequence[int], anchor_index: int
) -> FrameTransport:
    """Fit a real K-state transport from supplied dimensionless features and overlaps.

    Provide a full-rank (N,P) feature matrix, M ordered training indices and
    (N,M,K,K) blocks S[i,j] with bra states at i and ket states at landmarks[j].
    Retain the same isolated K-state subspace convention throughout. Inputs
    must describe one molecular system, basis and coordinate convention.
    Invalid shapes, anchor, rank or inconsistent physical data raise ValueError.
    """
    x = _features(features)
    n, p = x.shape
    ids = _indices(landmarks, n)
    if type(anchor_index) is not int or anchor_index not in ids:
        raise ValueError("the anchor must be a landmark")
    c = _real(columns)
    if c.ndim != 4 or c.shape[:2] != (n, len(ids)) or c.shape[2] != c.shape[3] or not c.shape[2]:
        raise ValueError("expected N x M square overlap blocks")
    k = c.shape[2]
    if not np.allclose(c[ids, np.arange(len(ids))], np.eye(k), atol=_TOL, rtol=0):
        raise ValueError("self-overlaps must be identity")
    if np.linalg.svd(c, compute_uv=False).max() > 1 + _TOL:
        raise ValueError("physical overlap must be a contraction")
    u, sigma, vt = np.linalg.svd(c[:, ids.index(anchor_index)].swapaxes(1, 2))
    if sigma.min() < MIN_SINGULAR:
        raise ValueError("poor anchor projection")
    q = u @ vt
    aligned = q[:, None] @ c @ q[None, ids].swapaxes(-1, -2)
    b, _, condition = _nystrom(aligned, ids)
    coeff = np.linalg.pinv(x) @ b.reshape(n, -1)
    return FrameTransport(coeff.reshape(p, k, -1).transpose(0, 2, 1), condition, float(sigma.min()))
