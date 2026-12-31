"""Independent checks of the shared H3+ Hamiltonian and transition operator."""

from itertools import permutations

import pytest
import torch

from generaldia.electronic_structure.h3plus_ci import h3plus_triangle
from generaldia.h3plus_optics import H3PlusOpticalModel, fit_h3plus_optics


def known_model(sign=1):
    model = H3PlusOpticalModel()
    h = model.hamiltonian
    with torch.no_grad():
        h.scalar_coefficients.copy_(
            torch.tensor(
                [
                    [-1.2, 0.03, 0.02, 0.001, 0.002, 0.0001],
                    [-0.4, 0.05, -0.01, 0.002, 0.001, 0.0002],
                ]
            )
        )
        h.splitting_coefficients.copy_(sign * torch.tensor([0.06, 0.005, 0.001, 0.008]))
        model.coefficients[0] = 1.8
        model.coefficients[1:] = torch.linspace(0.002, 0.01, model.coefficients.numel() - 1)
    return model


@torch.no_grad()
def eigenstate_sum(model, positions):
    """Resolve each line explicitly in the adiabatic basis, including its own gap."""
    energy, frame = torch.linalg.eigh(model.hamiltonian.from_positions(positions))
    moments = model.transition_matrix(positions) @ frame[..., 1:]
    q = sum(v[..., :, None] * v[..., None, :] for v in moments.unbind(-1))
    f = (2 / 3) * sum(
        (energy[..., j + 1] - energy[..., 0]) * moments[..., j].square().sum(-1) for j in range(2)
    )
    return energy, q, f


def test_equilateral_isotropy_and_smooth_cartesian_derivatives():
    model = known_model()
    center = torch.tensor(h3plus_triangle()).requires_grad_()
    q, f = model(center)
    strength = (0.875 * 1.8) ** 2 / 2
    expected = torch.diag(torch.tensor([strength, strength, 0.0]))
    torch.testing.assert_close(q, expected, atol=1e-12, rtol=0)
    torch.testing.assert_close(f, (2 / 3) * 0.8 * expected.trace(), atol=1e-12, rtol=0)
    assert torch.autograd.gradcheck(model, (center,), eps=1e-6, atol=1e-7, rtol=1e-5)


@torch.no_grad()
def test_translations_rotations_reflections_and_all_proton_permutations():
    model = known_model()
    xyz = torch.tensor(h3plus_triangle(0.89, 0.047, -0.022))
    d = model.transition_matrix(xyz)
    q, f = model(xyz)
    torch.testing.assert_close(d @ torch.ones(3), torch.zeros(3), atol=1e-12, rtol=0)
    torch.testing.assert_close(q, d @ d.T, atol=1e-12, rtol=0)
    rotation, _ = torch.linalg.qr(torch.tensor([[1.0, 2, 3], [-3, 2, 1], [1, -1, 2]]))
    bonds = [(0, 1), (0, 2), (1, 2)]
    for perm in permutations(range(3)):
        induced = [bonds.index(tuple(sorted((perm[i], perm[j])))) for i, j in bonds]
        for r in (rotation, -rotation):
            moved = xyz[list(perm)] @ r.T + torch.tensor([3.0, -2.0, 1.0])
            moved_q, moved_f = model(moved)
            torch.testing.assert_close(
                model.transition_matrix(moved), r @ d[:, induced], atol=1e-12, rtol=0
            )
            torch.testing.assert_close(moved_q, r @ q @ r.T, atol=1e-12, rtol=0)
            torch.testing.assert_close(moved_f, f, atol=1e-12, rtol=0)


def test_isospectral_sign_flip_preserves_tensor_but_changes_oscillator():
    xyz = torch.tensor(h3plus_triangle(0.875, 0.06, 0.015))
    original, flipped = known_model(), known_model(-1)
    e, q, f = eigenstate_sum(original, xyz)
    other_e, other_q, other_f = eigenstate_sum(flipped, xyz)
    torch.testing.assert_close(e, other_e, atol=1e-12, rtol=0)
    torch.testing.assert_close(q, other_q, atol=1e-12, rtol=0)
    assert abs(f - other_f) > 1e-3
    # Replacing both gaps by their mean erases the entire sign-sensitive term.
    averaged = (2 / 3) * (e[1:].mean() - e[0]) * q.trace()
    torch.testing.assert_close((f + other_f) / 2, averaged, atol=1e-12, rtol=0)
    torch.testing.assert_close(original(xyz), (q, f), atol=1e-12, rtol=0)
    torch.testing.assert_close(flipped(xyz), (other_q, other_f), atol=1e-12, rtol=0)


@pytest.mark.parametrize("sign", [-1, 1])
def test_fit_selects_either_alignment_from_training_oscillators(sign):
    truth = known_model(sign)
    rng = torch.Generator().manual_seed(127)
    xyz = torch.tensor(h3plus_triangle()) + 0.018 * torch.randn(64, 3, 3, generator=rng)
    training, heldout = xyz[:48], xyz[48:]
    fit = fit_h3plus_optics(training, *eigenstate_sum(truth, training), seed=7)
    _, target_q, target_f = eigenstate_sum(truth, heldout)
    q, f = fit.model(heldout)
    torch.testing.assert_close(q, target_q, atol=1e-10, rtol=0)
    torch.testing.assert_close(f, target_f, atol=2e-6, rtol=0)
    torch.testing.assert_close(
        fit.model.hamiltonian.from_positions(heldout),
        truth.hamiltonian.from_positions(heldout),
        atol=2e-6,
        rtol=0,
    )


@pytest.mark.parametrize(
    ("kind", "message"),
    [
        ("complex", "finite real"),
        ("nan", "finite real"),
        ("shape", "oscillator sums"),
        ("ground", "isolated"),
        ("skew", "symmetric"),
        ("negative", "positive rank-two"),
        ("rank-one", "positive rank-two"),
        ("perpendicular", "molecular plane"),
        ("inconsistent", "inconsistent"),
        ("unresolved", "do not resolve"),
    ],
)
def test_invalid_or_uninformative_labels_fail_closed(kind, message):
    xyz = torch.stack(
        [
            torch.tensor(h3plus_triangle(b, x, y))
            for b in (0.85, 0.875, 0.90)
            for x, y in ((0.02, 0.01), (0.06, 0.02), (-0.01, -0.04), (0.04, -0.05))
        ]
    )
    energy, q, f = eigenstate_sum(known_model(), xyz)
    if kind == "complex":
        q = q.to(torch.complex128)
    elif kind == "nan":
        f[0] = float("nan")
    elif kind == "shape":
        f = f[:, None]
    elif kind == "ground":
        energy[0, 0] = energy[0, 1]
    elif kind == "skew":
        q[0, 0, 1] += 1
    elif kind == "negative":
        q[0, 0, 0] = -1
    elif kind == "rank-one":
        q[0] = torch.diag(torch.tensor([1.0, 0, 0]))
    elif kind == "perpendicular":
        q[0, 2, 2] = 1
    elif kind == "inconsistent":
        f[0] += 1
    else:
        f = (2 / 3) * (energy[:, 1:].mean(-1) - energy[:, 0]) * q.diagonal(dim1=1, dim2=2).sum(-1)
    with pytest.raises(ValueError, match=message):
        fit_h3plus_optics(xyz, energy, q, f)


def test_inference_rejects_unphysical_gaps_and_overflow():
    model = known_model()
    xyz = torch.tensor(h3plus_triangle())
    with torch.no_grad():
        model.hamiltonian.scalar_coefficients[1, 0] = -2
        with pytest.raises(ValueError, match="above"):
            model(xyz)
        model.hamiltonian.scalar_coefficients[1, 0] = -0.4
        model.coefficients[0] = 1e200
        with pytest.raises(ValueError, match="nonfinite optical prediction"):
            model(xyz)
        with pytest.raises(ValueError, match="nonfinite optical features"):
            model(xyz * 1e145)
