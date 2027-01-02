"""Mixed-basis determinant overlaps for small, real closed-shell FCI frames."""

from __future__ import annotations

from collections.abc import Sequence
from math import comb

import numpy as np
from numpy.typing import NDArray

from ..frame_transport import _real
from .determinant_frames import DeterminantFrame


def _identity(frame: DeterminantFrame) -> tuple:
    """Check the finite full-orbital representation, including its local metric."""
    if not isinstance(frame, DeterminantFrame):
        raise TypeError("expected DeterminantFrame instances")
    mol = frame.mol
    numbers = tuple(map(int, mol.atom_charges()))
    electrons = sum(numbers) - mol.charge
    if mol.spin != 0 or electrons not in (2, 4, 6):
        raise ValueError("expected a spin-zero two-, four- or six-electron frame")
    n = mol.nao_nr()
    if electrons == 6 and not 3 <= n <= 7:
        raise ValueError("six-electron overlaps require three to seven spatial orbitals")
    count = comb(n, int(electrons) // 2)
    mo = _real(frame.mo)
    roots, energies = _real(frame.roots), _real(frame.energies)
    if mo.shape != (n, n) or energies.ndim != 1 or not energies.size:
        raise ValueError("expected full molecular orbitals and a nonempty energy vector")
    if roots.shape != (len(energies), count, count):
        raise ValueError("inconsistent determinant dimensions")
    metric = _real(mol.intor_symmetric("int1e_ovlp"))
    if metric.shape != (n, n) or not np.allclose(mo.T @ metric @ mo, np.eye(n), atol=1e-9, rtol=0):
        raise ValueError("expected orthonormal molecular orbitals")
    c = roots.reshape(len(energies), -1)
    if not np.allclose(c @ c.T, np.eye(len(c)), atol=1e-9, rtol=0):
        raise ValueError("expected orthonormal determinant states")
    return numbers, mol.charge, mol.basis, n


def _exterior(orbital: NDArray[np.float64], occupied: int) -> NDArray[np.float64]:
    """Lift the orbital overlap to one spin sector in ascending bit-string order."""
    if occupied == 1:
        return orbital
    if occupied == 3:
        # Increasing bit-string order means the highest occupied bit
        # changes slowest. Each minor uses ascending orbitals for its sign.
        ids = np.array(
            [(i, j, k) for k in range(2, len(orbital)) for j in range(1, k) for i in range(j)]
        )
        return np.linalg.det(orbital[ids[:, None, :, None], ids[None, :, None, :]])
    if occupied != 2:
        raise ValueError("expected one, two or three occupied orbitals per spin")
    # Two occupied orbitals i < j. Sort by high bit j, then low bit i.
    j, i = np.tril_indices(len(orbital), k=-1)
    return (
        orbital[i[:, None], i] * orbital[j[:, None], j]
        - orbital[i[:, None], j] * orbital[j[:, None], i]
    )


def _block(left: DeterminantFrame, right: DeterminantFrame, k: int | None) -> NDArray[np.float64]:
    from pyscf import gto

    ao = _real(gto.intor_cross("int1e_ovlp", left.mol, right.mol))
    if ao.shape != (len(left.mo), len(right.mo)):
        raise ValueError("invalid cross-AO dimensions")
    orbital = left.mo.T @ ao @ right.mo
    if np.linalg.svd(orbital, compute_uv=False)[0] > 1 + 1e-9:
        raise ValueError("expected a contractive orbital overlap")
    d = _exterior(orbital, left.mol.nelec[0])
    # The alpha and beta determinants have identical overlap matrices in
    # a restricted spin-zero calculation. Never form their Kronecker product.
    bra = left.roots[:k]
    ket = d @ right.roots[:k] @ d.T
    result = bra.reshape(len(bra), -1) @ ket.reshape(len(ket), -1).T
    if not np.isfinite(result).all() or np.linalg.svd(result, compute_uv=False)[0] > 1 + 1e-9:
        raise ValueError("expected a finite contractive state overlap")
    return result


def determinant_overlap(left: DeterminantFrame, right: DeterminantFrame) -> NDArray[np.float64]:
    """Return the dimensionless physical overlaps in the two supplied gauges.

    Rows index all left bra states and columns all right ket states. Preserve
    atom labels and the same charge and basis. Raise ValueError on incompatible
    molecules, dimensions, normalization or noncontractive overlaps.
    """
    if _identity(left) != _identity(right):
        raise ValueError("expected the same atom order, charge and basis")
    return _block(left, right, None)


class DeterminantColumnReader:
    """Collect sparse physical overlaps for the first n_states at each frame.

    Supply fixed, ordered real frames for one molecule and basis. Do not
    modify them while this reader is active. Pair and column requests
    share one cached block per distinct unordered off-diagonal pair.
    Successful blocks survive an interrupted column, but the landmark
    index is recorded only once the whole column is available. Invalid
    inputs raise ValueError or TypeError for unexpected frame types.
    """

    def __init__(self, frames: Sequence[DeterminantFrame], n_states: int) -> None:
        self._frames = tuple(frames)
        if not self._frames or type(n_states) is not int or n_states < 1:
            raise ValueError("expected training frames and a positive integer state count")
        identities = [_identity(f) for f in self._frames]
        if any(key != identities[0] for key in identities[1:]):
            raise ValueError("expected the same atom order, charge and basis")
        if any(len(f.energies) < n_states for f in self._frames):
            raise ValueError("frames must cover the requested states")
        self._k = n_states
        self._blocks: dict[tuple[int, int], NDArray[np.float64]] = {}
        self._columns: dict[int, None] = {}

    @property
    def indices(self) -> tuple[int, ...]:
        """Return zero-based landmark indices in acquisition order."""
        return tuple(self._columns)

    @property
    def pairs(self) -> int:
        """Return the number of distinct unordered off-diagonal pairs acquired."""
        return len(self._blocks)

    def _check_index(self, index: int) -> None:
        if type(index) is not int or not 0 <= index < len(self._frames):
            raise ValueError("expected an in-range integer frame index")

    def _pair(self, i: int, j: int) -> NDArray[np.float64]:
        if i == j:
            return np.eye(self._k)
        key = (i, j) if i < j else (j, i)
        if key not in self._blocks:
            block = _block(self._frames[i], self._frames[j], self._k)
            self._blocks[key] = block if i < j else block.T
        cached = self._blocks[key]
        return cached if i < j else cached.T

    def pair(self, i: int, j: int) -> NDArray[np.float64]:
        """Return a copy of the (K,K) block with bra at i and ket at j.

        Both indices must be in-range integers. Self-overlaps return
        identity without a physical read. Pair requests add no landmarks.
        """
        self._check_index(i)
        self._check_index(j)
        return self._pair(i, j).copy()

    def __call__(self, index: int) -> NDArray[np.float64]:
        """Return a copy of the (N,K,K) overlap column with ket frame at index."""
        self._check_index(index)
        column = np.empty((len(self._frames), self._k, self._k))
        for i in range(len(self._frames)):
            column[i] = self._pair(i, index)
        self._columns[index] = None
        return column
