"""Geometry-dependent overlaps for the real, equilateral-aligned H3+ models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .h3plus_manifold import MIN_SINGULAR, _design, _real

_TOL = 1e-9


@dataclass(frozen=True)
class TransportFit:
    """Polynomial frame coefficients in an auxiliary Euclidean space.

    Columns of each predicted frame use the same anchor coordinates as
    the corresponding ManifoldFit. Only their overlaps are identifiable.
    """

    coefficients: NDArray[np.float64]

    def frames(self, positions: ArrayLike) -> NDArray[np.float64]:
        """Evaluate orthonormal columns (N,D,K) on aligned triangles in angstrom."""
        raw = np.tensordot(_design(positions), self.coefficients, axes=1)
        left, sigma, right_t = np.linalg.svd(raw, full_matrices=False)
        if sigma.min() < MIN_SINGULAR:
            raise ValueError("poorly conditioned predicted frame")
        return left @ right_t

    def links(self, left: ArrayLike, right: ArrayLike) -> NDArray[np.float64]:
        """Return paired anchor-frame overlaps (N,K,K) with left states in rows."""
        a, b = self.frames(left), self.frames(right)
        if len(a) != len(b):
            raise ValueError("expected matching batches of link endpoints")
        return a.swapaxes(-2, -1) @ b


def fit_transport(positions: ArrayLike, overlaps: ArrayLike, anchor_index: int) -> TransportFit:
    """Learn moving frames using only pairwise physical overlaps on the training set.

    overlaps[i,j] is Phi_i.T @ Phi_j for K=3 or 6 energy-ordered singlets.
    Include the equilateral training reference at anchor_index. Use the same
    retained states and aligned Cartesian axes as the Hamiltonian fit.
    """
    design = _design(positions)
    n, p = design.shape
    gram = _real(overlaps)
    if gram.shape not in ((n, n, 3, 3), (n, n, 6, 6)):
        raise ValueError("expected (N,N,K,K) pairwise overlaps with K=3 or 6")
    if type(anchor_index) is not int or not 0 <= anchor_index < n:
        raise ValueError("invalid anchor index")
    k = gram.shape[-1]
    idx = np.arange(n)
    if not np.allclose(gram[idx, idx], np.eye(k), atol=_TOL, rtol=0):
        raise ValueError("each diagonal block must be the identity")
    blocks = gram.transpose(0, 2, 1, 3).reshape(n * k, n * k)
    if not np.allclose(blocks, blocks.T, atol=_TOL, rtol=0):
        raise ValueError("overlap Gram matrix must be symmetric")
    # A pairwise contraction test alone misses incompatible triples of frames.
    # The diagonal shift is used only for this numerical PSD test.
    try:
        np.linalg.cholesky(blocks + _TOL * np.eye(n * k))
    except np.linalg.LinAlgError as exc:
        raise ValueError("overlap Gram matrix must be positive semidefinite") from exc

    u, sigma, vt = np.linalg.svd(gram[anchor_index])
    if sigma.min() < MIN_SINGULAR:
        raise ValueError("poorly conditioned projection onto the anchor")
    q = u @ vt
    # With F_i = Phi_i Q_i.T the aligned Gram blocks are Q_i S_ij Q_j.T.
    aligned = q[:, None] @ gram @ q[None].swapaxes(-2, -1)
    if np.linalg.matrix_rank(design) < p:
        raise ValueError("training geometries do not span the polynomial basis")
    # Apply the least-squares map independently to both geometry indices.
    # This is the Gram matrix of the polynomial coefficients of F itself.
    weights = np.kron(np.linalg.pinv(design), np.eye(k))
    flat = aligned.transpose(0, 2, 1, 3).reshape(n * k, n * k)
    kernel = weights @ flat @ weights.T
    values, vectors = np.linalg.eigh((kernel + kernel.T) / 2)
    if values[0] < -_TOL:
        raise ValueError("indefinite coefficient Gram matrix")
    factor = vectors * np.sqrt(np.maximum(values, 0))
    return TransportFit(factor.reshape(p, k, p * k).transpose(0, 2, 1))
