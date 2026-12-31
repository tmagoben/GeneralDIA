"""Local A1-E mixing learned from dipole-weighted cross-geometry overlaps.

The mixed model assumes identity transport in its three-dimensional bond
frame. A simultaneous change of operators and connection leaves the data
unchanged. No physical CI coefficient vectors are aligned across geometries.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .h3plus_optics import H3PlusOpticalModel


def dipole_weighted_overlap(
    overlap: Tensor, target_dipoles: Tensor, *, minimum_ground_overlap: float = 0.95
) -> Tensor:
    """Return B_ij in e*bohr, with the dipoles evaluated at the target j.

    S[...,m,n] = <m_i|n_j> for the ground and excited pair at each endpoint.
    D[...,alpha,e] = <g_j|mu_alpha|e_j>. The contraction S_ge D† / S_gg
    is invariant to both ground phases and the target pair's unitary frame.
    Use one common Cartesian embedding for the two endpoint geometries.
    """
    s = torch.as_tensor(overlap)
    d = torch.as_tensor(target_dipoles, device=s.device)
    if s.shape[-2:] != (3, 3) or d.shape != (*s.shape[:-2], 3, 2):
        raise ValueError("expected (...,3,3) overlaps and matching (...,3,2) dipoles")
    if any(
        not (x.is_floating_point() or x.is_complex()) or not torch.isfinite(x).all() for x in (s, d)
    ):
        raise ValueError("overlaps and dipoles must be finite floating-point or complex tensors")
    if s.dtype in (torch.float16, torch.bfloat16):
        s = s.float()
    if not 0 < minimum_ground_overlap <= 1:
        raise ValueError("minimum_ground_overlap must be in (0,1]")
    tol = max(1e-10, 32 * torch.finfo(s.real.dtype).eps)
    if bool((torch.linalg.svdvals(s).amax(-1) > 1 + tol).any()):
        raise ValueError("overlaps must be contractions")
    ground = s[..., 0, 0]
    if bool((ground.abs() < minimum_ground_overlap).any()):
        raise ValueError("unresolved ground-state overlap")
    result = (d.conj() * s[..., None, 0, 1:]).sum(-1) / ground[..., None]
    if not torch.isfinite(result).all():
        raise ValueError("nonfinite dipole-weighted overlap")
    return result


class H3PlusMixedModel(nn.Module):
    """Frozen optical fit with a six-coefficient, permutation-covariant tilt.

    Coordinates are in angstrom. The ground-state tilt t lies in the E
    plane and the normalized ground vector is (a+t)/sqrt(1+t.t).
    """

    def __init__(self, optical: H3PlusOpticalModel) -> None:
        super().__init__()
        self.optical = deepcopy(optical).requires_grad_(False)
        coeff = optical.coefficients
        self.coefficients = nn.Parameter(coeff.new_zeros(6))
        self.register_buffer("a", coeff.new_ones(3) / 3**0.5)

    def _features(self, positions: Tensor) -> Tensor:
        # The last six optical inputs transform as bond vectors. Remove A1.
        basis = self.optical._design(positions)[..., 6:]
        return self.optical.hamiltonian.e_projector @ basis

    def rotation(self, positions: Tensor) -> Tensor:
        """Minimal rotation from a to the tilted ground vector, smooth at t=0."""
        t = self._features(positions) @ self.coefficients
        norm2 = t.square().sum(-1, keepdim=True)
        if not torch.isfinite(norm2).all():
            raise ValueError("nonfinite mixing amplitude")
        c = (1 + norm2).rsqrt()
        u = (c * t).unsqueeze(-1)
        c = c.unsqueeze(-1)
        a = self.a[:, None]
        return (
            self.optical.hamiltonian.e_projector
            + c * (a @ a.T)
            + u @ a.T
            - a @ u.mT
            - (u @ u.mT) / (1 + c)
        )

    def forward(self, positions: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return (mixed Hamiltonian, normalized ground vector, transition block).

        D is Cartesian by latent coordinate. It annihilates the ground
        vector. Permanent ionic dipoles are outside this transition block.
        """
        rotation = self.rotation(positions)
        h = self.optical.hamiltonian.from_positions(positions)
        d = self.optical.transition_matrix(positions)
        if not torch.isfinite(h).all() or not torch.isfinite(d).all():
            raise ValueError("nonfinite optical model")
        # The A1 label must still denote the unique lowest state before tilting.
        ground = (h * self.optical.hamiltonian.a1_projector).sum((-2, -1))
        if bool((torch.linalg.eigvalsh(h.detach())[..., 1] <= ground + 1e-10).any()):
            raise ValueError("A1 ground state is not isolated")
        return rotation @ h @ rotation.mT, rotation @ self.a, d @ rotation.mT

    def link_vector(self, left: Tensor, right: Tensor) -> Tensor:
        """Evaluate the directed vector between two equally shaped sets of triangles."""
        _, g_i, _ = self(left)
        _, g_j, d_j = self(right)
        if g_i.shape != g_j.shape:
            raise ValueError("link endpoints must have the same batch shape")
        overlap = (g_i * g_j).sum(-1, keepdim=True)
        if bool((overlap.abs() < 0.95).any()):
            raise ValueError("unresolved model ground-state overlap")
        return (d_j @ g_i.unsqueeze(-1)).squeeze(-1) / overlap


@dataclass(frozen=True)
class H3PlusMixingFit:
    model: H3PlusMixedModel
    relative_error: float
    condition_number: float


@torch.no_grad()
def fit_h3plus_mixing(
    optical: H3PlusOpticalModel, positions: Tensor, targets: Tensor
) -> H3PlusMixingFit:
    """Fit only center-to-shape links, using a frozen dev9 optical model.

    Each target must start at its equilateral anchor and end at positions[k].
    At an anchor U_i=I, so B_ij = -D9_j t_j exactly. Fit the Cartesian
    vector directly by ordinary least squares on CPU in double precision.
    """
    xyz, b = (torch.as_tensor(x).detach().cpu() for x in (positions, targets))
    if xyz.ndim != 3 or xyz.shape[1:] != (3, 3) or len(xyz) < 3 or b.shape != (len(xyz), 3):
        raise ValueError("expected N>=3 positions (N,3,3) and link vectors (N,3)")
    if any(not x.is_floating_point() or not torch.isfinite(x).all() for x in (xyz, b)):
        raise ValueError("mixing data must be finite and real")
    xyz, b = xyz.double(), b.double()
    if optical.coefficients.dtype != torch.float64:
        raise ValueError("mixing fit requires a float64 optical checkpoint")
    model = H3PlusMixedModel(optical).cpu()
    _, _, d = model(xyz)
    design = -(d @ model._features(xyz)).flatten(0, 1)
    condition = float(torch.linalg.cond(design))
    if not (0 < condition < 1e8):
        raise ValueError("mixing design is rank deficient or ill-conditioned")
    signal = torch.linalg.vector_norm(b)
    if not 1e-12 < float(signal) < float("inf"):
        raise ValueError("unresolved mixing signal")
    solution = torch.linalg.lstsq(design, b.flatten()).solution
    model.coefficients.copy_(solution)
    residual = torch.linalg.vector_norm(design @ solution - b.flatten()) / signal
    if not torch.isfinite(residual) or bool(
        ((model.rotation(xyz) @ model.a) @ model.a < 0.95).any()
    ):
        raise ValueError("fit leaves the resolved ground-overlap domain")
    return H3PlusMixingFit(model, float(residual), condition)
