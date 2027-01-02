"""Physical training overlaps in local two-electron singlet eigenframes."""

from __future__ import annotations

from collections.abc import Sequence
from functools import reduce

import numpy as np
from numpy.typing import NDArray

from .h3plus_frames import SingletFrame, _frame_identity


def _validate_frames(frames: Sequence[SingletFrame], n_states: int) -> int:
    if not frames or type(n_states) is not int or n_states < 1:
        raise ValueError("expected training frames and a positive integer state count")
    numbers = _frame_identity(frames[0])
    m = frames[0].mol.nao_nr()
    for f in frames:
        if _frame_identity(f) != numbers:
            raise ValueError("expected the same molecule and atom order")
        if f.mol.nao_nr() != m or f.mol.basis != frames[0].mol.basis:
            raise ValueError("all training frames must use the same orbital basis")
        if len(f.energies) < n_states:
            raise ValueError("training coefficients must cover the requested singlets")
    return m


def _check_metric(metric: NDArray, rows: int, cols: int) -> None:
    if metric.shape != (rows, cols) or not np.isrealobj(metric) or not np.isfinite(metric).all():
        raise ValueError("expected finite real AO overlaps with matching orbital dimensions")


def singlet_gram(frames: Sequence[SingletFrame], n_states: int = 6) -> NDArray[np.float64]:
    """Return (N,N,K,K) overlaps of the first K singlets at each training geometry.

    Block [i,j] has bra states at i and ket states at j, in the input gauges.
    The concatenated AO basis serves only to batch mixed overlap integrals.
    No electronic calculation or orthogonalization uses the combined system.
    """
    m = _validate_frames(frames, n_states)
    from pyscf import gto

    n, k = len(frames), n_states
    combined = reduce(gto.conc_mol, (f.mol for f in frames))
    metric = combined.intor_symmetric("int1e_ovlp")
    _check_metric(metric, n * m, n * m)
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


def singlet_columns(
    frames: Sequence[SingletFrame], landmarks: Sequence[int], n_states: int = 6
) -> NDArray[np.float64]:
    """Evaluate only N x M overlaps, never an all-training-pairs AO metric.

    One rectangular AO call handles all non-landmark to landmark overlaps.
    The remaining M x M block is symmetric. Both use the same ordered AO
    products as singlet_gram.
    """
    from ..frame_transport import _indices

    ids = _indices(landmarks, len(frames))
    _validate_frames(frames, n_states)
    selected = [frames[i] for i in ids]
    square = singlet_gram(selected, n_states)
    n, m, k = len(frames), len(ids), n_states
    result = np.empty((n, m, k, k))
    result[ids] = square
    other = sorted(set(range(n)).difference(ids))
    if not other:
        return result
    rest = [frames[i] for i in other]
    result[other] = _cross_columns(rest, selected, k)
    return result


def _cross_columns(
    rest: Sequence[SingletFrame], selected: Sequence[SingletFrame], k: int
) -> NDArray[np.float64]:
    """Contract only the rectangular AO block between two disjoint frame lists."""
    from pyscf import gto

    d, m = selected[0].mol.nao_nr(), len(selected)
    left = reduce(gto.conc_mol, (f.mol for f in rest))
    right = reduce(gto.conc_mol, (f.mol for f in selected))
    ao = gto.intor_cross("int1e_ovlp", left, right)
    _check_metric(ao, len(rest) * d, m * d)
    cross = ao.reshape(len(rest), d, m, d).transpose(0, 2, 1, 3)
    ket = np.stack([f.coefficients[:, :k].T for f in selected]).reshape(m, k, d, d)
    result = np.empty((len(rest), m, k, k))
    for i, block in enumerate(cross):
        projected = block[:, None] @ ket @ block[:, None].swapaxes(-1, -2)
        result[i] = rest[i].coefficients[:, :k].T @ projected.reshape(m, k, d * d).swapaxes(-1, -2)
    return result


class SingletColumnReader:
    """Acquire dimensionless singlet overlaps one training landmark at a time.

    Supply N fixed, real SingletFrame objects for one molecule with the same
    atom order, basis and at least K = n_states states. Keep their data unchanged
    while the reader is in use. Each new index costs only the previously unseen
    pairs incident on that frame. The cache holds one (N,K,K) array per request
    for a distinct landmark. PySCF is required only for physical integrals.

    Raises TypeError for non-frame inputs and ValueError for empty, inconsistent
    or nonfinite data and invalid state counts.
    """

    def __init__(self, frames: Sequence[SingletFrame], n_states: int = 6) -> None:
        self._frames = tuple(frames)
        _validate_frames(self._frames, n_states)
        self._k = n_states
        self._columns: dict[int, NDArray[np.float64]] = {}

    @property
    def indices(self) -> tuple[int, ...]:
        """Return distinct zero-based landmark indices in acquisition order."""
        return tuple(self._columns)

    @property
    def pairs(self) -> int:
        """Return the number of distinct unordered off-diagonal pairs acquired."""
        m = len(self._columns)
        return m * (2 * len(self._frames) - m - 1) // 2

    def __call__(self, index: int) -> NDArray[np.float64]:
        """Return a fresh real (N,K,K) column S[i,index] in the input gauges.

        Rows are bra states at i and columns are ket states at index. A repeat
        request uses no integrals. Raise ValueError on a bad index or invalid
        physical overlaps. Only complete, validated columns enter the cache.
        """
        n, k = len(self._frames), self._k
        if type(index) is not int or not 0 <= index < n:
            raise ValueError("expected an in-range integer frame index")
        if index in self._columns:
            return self._columns[index].copy()

        frame = self._frames[index]
        metric = frame.mol.intor_symmetric("int1e_ovlp")
        _check_metric(metric, frame.mol.nao_nr(), frame.mol.nao_nr())
        c = frame.coefficients[:, :k]
        if not np.allclose(c.T @ np.kron(metric, metric) @ c, np.eye(k), atol=1e-9, rtol=0):
            raise ValueError("expected orthonormal singlets within the requested frame")
        column = np.empty((n, k, k), dtype=np.float64)
        column[index] = np.eye(k)
        for i, previous in self._columns.items():
            column[i] = previous[index].T
        unseen = [i for i in range(n) if i != index and i not in self._columns]
        if unseen:
            rest = [self._frames[i] for i in unseen]
            block = _cross_columns(rest, [frame], k)[:, 0]
            if (
                not np.isfinite(block).all()
                or np.linalg.svd(block, compute_uv=False).max() > 1 + 1e-9
            ):
                raise ValueError("expected finite contractive singlet overlaps")
            column[unseen] = block
        self._columns[index] = column
        return column.copy()
