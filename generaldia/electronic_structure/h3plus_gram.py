"""Physical training overlaps in the local singlet eigenframes of H3+."""

from __future__ import annotations

from collections.abc import Sequence
from functools import reduce

import numpy as np
from numpy.typing import NDArray

from .h3plus_frames import SingletFrame


def singlet_gram(frames: Sequence[SingletFrame], n_states: int = 6) -> NDArray[np.float64]:
    """Return (N,N,K,K) overlaps of the first K singlets at each training geometry.

    Block [i,j] has bra states at i and ket states at j, in the input gauges.
    The concatenated AO basis serves only to batch mixed overlap integrals.
    No electronic calculation or orthogonalization uses the combined system.
    """
    if not frames or type(n_states) is not int or n_states < 1:
        raise ValueError("expected training frames and a positive integer state count")
    if not all(isinstance(f, SingletFrame) for f in frames):
        raise TypeError("expected SingletFrame instances")

    from pyscf import gto

    n, k = len(frames), n_states
    m = frames[0].mol.nao_nr()
    for f in frames:
        if f.mol.nao_nr() != m or f.mol.basis != frames[0].mol.basis:
            raise ValueError("all training frames must use the same orbital basis")
        c = f.coefficients
        if c.shape != (m * m, len(f.energies)) or c.shape[1] < k:
            raise ValueError("training coefficients must cover the requested singlets")
        if c.dtype.kind not in "iuf" or not np.isfinite(c).all():
            raise ValueError("expected finite real singlet coefficients")

    combined = reduce(gto.conc_mol, (f.mol for f in frames))
    metric = combined.intor_symmetric("int1e_ovlp")
    if not np.isrealobj(metric) or not np.isfinite(metric).all():
        raise ValueError("expected finite real AO overlaps")
    blocks = metric.reshape(n, m, n, m).transpose(0, 2, 1, 3)
    states = np.stack([f.coefficients[:, :k].T for f in frames]).reshape(n, k, m, m)
    gram = np.empty((n, n, k, k), dtype=np.float64)
    for i, row in enumerate(blocks):
        # S_ij C_j S_ij^T applies the two electron overlaps without forming
        # the Kronecker product. Only one triangular row is needed at a time.
        cross = row[: i + 1, None]
        projected = cross @ states[: i + 1] @ cross.swapaxes(-1, -2)
        ket = projected.reshape(i + 1, k, m * m)
        gram[i, : i + 1] = states[i].reshape(k, m * m) @ ket.swapaxes(-1, -2)
        gram[:i, i] = gram[i, :i].swapaxes(-1, -2)
    diagonal = gram[np.arange(n), np.arange(n)]
    if not np.allclose(diagonal, np.eye(k), atol=1e-9, rtol=0):
        raise ValueError("expected orthonormal singlets within each training frame")
    return gram
