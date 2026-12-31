"""Local A1-to-E transition moments in the H3+ Hamiltonian's bond frame.

The transition block omits all permanent dipoles. Its right factor is a
model convention, not a reconstruction of the electronic wavefunctions.
Coordinates are angstrom, energies hartree and moments e*bohr.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor, nn

from .h3plus_model import H3PlusEquivariantHamiltonian, fit_h3plus_spectra, h3plus_bonds


def _opposite_vectors(positions: Tensor) -> Tensor:
    # Columns opposite bonds (01, 02, 12) are protons (2, 1, 0).
    return (positions - positions.mean(dim=-2, keepdim=True)).flip(-2).mT


def mean_gap_oscillator(energies: Tensor, line_tensors: Tensor) -> Tensor:
    """Oscillator sum if both excited states carried the mean excitation energy."""
    gap = energies[..., 1:3].mean(dim=-1) - energies[..., 0]
    return (2 / 3) * gap * line_tensors.diagonal(dim1=-2, dim2=-1).sum(-1)


class H3PlusOpticalModel(nn.Module):
    """Shared spectator-A1 Hamiltonian and real ground-to-doublet transition block."""

    def __init__(self) -> None:
        super().__init__()
        self.hamiltonian = H3PlusEquivariantHamiltonian()
        self.coefficients = nn.Parameter(torch.zeros(12, dtype=torch.float64))

    def _design(self, positions: Tensor) -> Tensor:
        scalars, d, t, r2 = self.hamiltonian._features(h3plus_bonds(positions))
        t = t[..., None]
        covariants = torch.stack(
            (d, t * d, t.square() * d, r2[..., None] * d, d.square(), t * d.square()), -1
        )
        design = torch.cat((scalars.unsqueeze(-2).expand_as(covariants), covariants), -1)
        if not torch.isfinite(design).all():
            raise ValueError("nonfinite optical features")
        return design

    def transition_matrix(self, positions: Tensor) -> Tensor:
        """Return D (..., Cartesian, bond) in e*bohr. The A1 column combination vanishes."""
        positions = torch.as_tensor(positions, device=self.coefficients.device)
        weights = self._design(positions) @ self.coefficients
        x = _opposite_vectors(positions.to(weights))
        return (x * weights[..., None, :]) @ self.hamiltonian.e_projector

    def forward(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        """Return Q (..., 3, 3) and f (...) without differentiating eigenvectors."""
        d = self.transition_matrix(positions)
        h = self.hamiltonian.from_positions(positions)
        ground = (h * self.hamiltonian.a1_projector).sum(dim=(-2, -1))
        identity = self.hamiltonian.a1_projector + self.hamiltonian.e_projector
        gap = h - ground[..., None, None] * identity
        # Lift the spectator zero mode by 1 Eh only for the positivity check.
        if not torch.isfinite(h).all() or bool(
            (torch.linalg.eigvalsh(gap.detach() + self.hamiltonian.a1_projector) <= 0).any()
        ):
            raise ValueError("both E states must lie above the A1 ground state")
        q = d @ d.mT
        f = (2 / 3) * ((d @ gap) * d).sum(dim=(-2, -1))
        if not torch.isfinite(q).all() or not torch.isfinite(f).all():
            raise ValueError("nonfinite optical prediction")
        return q, f


@dataclass(frozen=True)
class H3PlusOpticalFit:
    """Training MAEs refer to f minus its mean-gap contribution."""

    model: H3PlusOpticalModel
    seed: int
    splitting_multiplier: int
    selected_mae: float
    rejected_mae: float


def _weight_targets(positions: Tensor, q: Tensor) -> Tensor:
    """Choose the positive square root in the two-dimensional E plane."""
    if not torch.allclose(q, q.mT, atol=1e-10, rtol=0):
        raise ValueError("line tensors must be symmetric")
    u = positions.new_tensor([[2, 0], [-1, 1], [-1, -1]])
    u = u / torch.linalg.vector_norm(u, dim=0)
    x = _opposite_vectors(positions)
    y = x @ u
    if bool((torch.linalg.cond(y) > 1e8).any()):
        raise ValueError("ill-conditioned triangle")
    inverse = torch.linalg.pinv(y)
    values, vectors = torch.linalg.eigh(inverse @ q @ inverse.mT)
    if bool((values[:, 0] <= 1e-12 * values[:, 1].abs()).any()):
        raise ValueError("expected a positive rank-two in-plane line tensor")
    modes = u @ vectors
    w = (modes * values.sqrt().unsqueeze(-2)) @ modes.mT
    d = x @ w
    if not torch.allclose(d @ d.mT, q, atol=1e-9, rtol=1e-9):
        raise ValueError("line tensor must be supported on the molecular plane")
    # Invert W = P_E diag(weights) P_E on symmetric E-space matrices.
    diag = w.diagonal(dim1=-2, dim2=-1)
    return 3 * diag - diag.sum(-1, keepdim=True) / 2


def fit_h3plus_optics(
    positions: Tensor, energies: Tensor, line_tensors: Tensor, oscillators: Tensor, *, seed: int = 0
) -> H3PlusOpticalFit:
    """Fit local spectra, then Q, then one relative alignment using only training labels.

    Pass real float64 (N,3,3) positions, ordered (N,3) energies, (N,3,3) line tensors
    and (N,) oscillator sums in the units above. Requires a bright planar
    doublet and a resolvable oscillator signal. The fit uses CPU float64.
    """
    data = [
        torch.as_tensor(a).detach().cpu() for a in (positions, energies, line_tensors, oscillators)
    ]
    if any(not a.is_floating_point() or not torch.isfinite(a).all() for a in data):
        raise ValueError("expected finite real floating-point training data")
    xyz, energy, q, f = (a.double() for a in data)
    if xyz.ndim != 3 or xyz.shape[1:] != (3, 3) or q.shape != xyz.shape or f.shape != (len(xyz),):
        raise ValueError("expected positions and line tensors (N,3,3), oscillator sums (N,)")
    fit = fit_h3plus_spectra(h3plus_bonds(xyz), energy, seed=seed)
    if bool((energy[:, 1] <= energy[:, 0]).any()):
        raise ValueError("ground state must be isolated")
    model = H3PlusOpticalModel()
    model.hamiltonian = fit.model
    with torch.no_grad():
        design = model._design(xyz).flatten(0, 1)
        if torch.linalg.matrix_rank(design) < design.shape[1]:
            raise ValueError("training geometries must span all optical features")
        weights = _weight_targets(xyz, q)
        model.coefficients.copy_(torch.linalg.lstsq(design, weights.flatten()).solution)

        # The two squared singular values of D bound the strength available
        # to each split line, independent of the unknown electronic frame.
        target = f - mean_gap_oscillator(energy, q)
        strengths = torch.linalg.eigvalsh(q)
        bound = (energy[:, 2] - energy[:, 1]) * (strengths[:, 2] - strengths[:, 1]) / 3
        if bool((target.abs() > bound + 1e-9).any()):
            raise ValueError("oscillator sums are inconsistent with energies and line tensors")

        prediction_q, prediction_f = model(xyz)
        spectrum = torch.linalg.eigvalsh(model.hamiltonian.from_positions(xyz))
        signal = prediction_f - mean_gap_oscillator(spectrum, prediction_q)
        # Reversing the traceless E splitting changes only the sign of this signal.
        plus = float((target - signal).abs().mean())
        minus = float((target + signal).abs().mean())
        if not isfinite(plus + minus) or abs(plus - minus) <= 1e-10:
            raise ValueError("training oscillator data do not resolve the splitting alignment")
        multiplier = 1 if plus < minus else -1
        model.hamiltonian.splitting_coefficients.mul_(multiplier)
    return H3PlusOpticalFit(model, seed, multiplier, min(plus, minus), max(plus, minus))
