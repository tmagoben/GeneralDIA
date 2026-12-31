"""Gauge, co-transport and recovery checks for the local H3+ mixing model."""

from itertools import permutations
from math import sqrt

import pytest
import torch

from generaldia.electronic_structure.h3plus_ci import h3plus_triangle
from generaldia.h3plus_mixing import H3PlusMixedModel, dipole_weighted_overlap, fit_h3plus_mixing
from generaldia.h3plus_optics import H3PlusOpticalModel


def known_model():
    optical = H3PlusOpticalModel()
    with torch.no_grad():
        optical.hamiltonian.scalar_coefficients[:, 0] = torch.tensor([-1.2, -0.4])
        optical.hamiltonian.splitting_coefficients[0] = 0.06
        optical.coefficients[0] = 1.8
        model = H3PlusMixedModel(optical)
        model.coefficients.copy_(torch.tensor([0.06, -0.01, 0.005, 0.003, 0.012, -0.002]))
    return optical, model


def test_signed_link_is_invariant_to_complex_frame_changes_at_both_ends():
    overlap = torch.tensor([[0.8, -0.6, 0], [0.6, 0.8, 0], [0, 0, 1]], dtype=torch.complex128)
    dipoles = torch.tensor([[2, 1], [1, -2], [0, 1]], dtype=torch.complex128)
    # Only the first target line contributes, with signed coefficient -0.6/0.8.
    expected = torch.tensor([-1.5, -0.75, 0.0])
    a, b, c = torch.exp(1j * torch.tensor([0.6, -0.4, 1.1]))
    v = c * torch.tensor([[1, 1j], [1j, 1]]) / sqrt(2)
    left, right = torch.block_diag(a, v.mH), torch.block_diag(b, v)
    links = torch.stack([overlap, left.mH @ overlap @ right])
    moments = torch.stack([dipoles, b.conj() * dipoles @ v])
    actual = dipole_weighted_overlap(links, moments, minimum_ground_overlap=0.75)
    torch.testing.assert_close(actual, expected.expand(2, 3), atol=1e-12, rtol=0, check_dtype=False)


def test_rotation_is_smooth_at_equilateral_center():
    _, model = known_model()
    center = torch.tensor(h3plus_triangle()).requires_grad_()
    torch.testing.assert_close(model.rotation(center), torch.eye(3), atol=1e-13, rtol=0)
    assert torch.autograd.gradcheck(model.rotation, (center,), atol=1e-7, rtol=1e-5)


@torch.no_grad()
def test_joint_transport_preserves_static_optics_and_matches_resolved_links():
    optical, model = known_model()
    xyz = torch.stack([torch.tensor(h3plus_triangle(0.87, s * 0.05, 0.02)) for s in (-1, 1)])
    u = model.rotation(xyz)
    h, ground, d = model(xyz)
    a = torch.ones(3) / sqrt(3)
    torch.testing.assert_close(u.mT @ u, torch.eye(3).expand_as(u), atol=1e-12, rtol=0)
    torch.testing.assert_close(h, u @ optical.hamiltonian.from_positions(xyz) @ u.mT)
    torch.testing.assert_close(ground, u @ a)
    torch.testing.assert_close(d, optical.transition_matrix(xyz) @ u.mT)
    e, frame = torch.linalg.eigh(h)
    moments = d @ frame[..., 1:]
    q, f = optical(xyz)
    torch.testing.assert_close(moments @ moments.mT, q, atol=1e-12, rtol=0)
    resolved = (2 / 3) * ((e[:, 1:] - e[:, :1]) * moments.square().sum(1)).sum(1)
    torch.testing.assert_close(resolved, f, atol=1e-12, rtol=0)
    frame[..., 0] = ground
    link = dipole_weighted_overlap(frame[0].T @ frame[1], moments[1])
    assert link.norm() > 1e-3
    torch.testing.assert_close(model.link_vector(*xyz), link, atol=1e-12, rtol=0)
    # Changing from fixed-basis transport to U_left U_right^T cancels the mixing.
    # That connection treats the endpoint rotations as a pure change of frame.
    pure_gauge = frame[0].T @ u[0] @ u[1].T @ frame[1]
    assert dipole_weighted_overlap(pure_gauge, moments[1]).norm() < 1e-12


@torch.no_grad()
def test_simultaneous_proton_permutations_and_rigid_motions_of_both_endpoints():
    _, model = known_model()
    xyz = torch.stack([torch.tensor(h3plus_triangle(0.89, 0.02, s * 0.04)) for s in (-1, 1)])
    link = model.link_vector(*xyz)
    u = model.rotation(xyz)
    rotation, _ = torch.linalg.qr(torch.tensor([[1.0, 2, 3], [-3, 2, 1], [1, -1, 2]]))
    for perm in permutations(range(3)):
        bonds = [2 - perm[2 - i] for i in range(3)]
        for r in (rotation, -rotation):
            moved = xyz[:, list(perm)] @ r.T + torch.tensor([2.0, -0.5, 1.0])
            torch.testing.assert_close(model.rotation(moved), u[:, bonds][:, :, bonds])
            torch.testing.assert_close(model.link_vector(*moved), r @ link, atol=1e-12, rtol=0)


def test_spokes_recover_mixing_and_predict_unseen_distorted_edges():
    optical, truth = known_model()
    train = torch.stack(
        [
            torch.tensor(h3plus_triangle(b, x, y))
            for b in (0.85, 0.875, 0.90)
            for x, y in ((0.02, 0.01), (0.06, 0.02), (-0.01, -0.04), (0.04, -0.05))
        ]
    )
    centers = torch.tensor(h3plus_triangle()).expand_as(train)
    targets = truth.link_vector(centers, train).detach()
    fitted = fit_h3plus_mixing(optical, train, targets).model
    torch.testing.assert_close(fitted.coefficients, truth.coefficients, atol=1e-10, rtol=0)
    edges = torch.stack(
        [torch.tensor(h3plus_triangle(0.8875, x, y)) for x, y in ((0.03, -0.02), (-0.01, 0.06))]
    )
    expected = truth.link_vector(edges, edges.flip(0))
    torch.testing.assert_close(
        fitted.link_vector(edges, edges.flip(0)), expected, atol=1e-10, rtol=0
    )


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("shape", "matching"),
        ("nonfinite", "finite"),
        ("contraction", "contractions"),
        ("ground", "unresolved"),
        ("floor", "minimum_ground_overlap"),
        ("overflow", "nonfinite"),
    ],
)
def test_invalid_overlap_inputs(case, message):
    s = torch.eye(3)
    d = torch.ones(3, 2)
    floor = 0.95
    if case == "shape":
        d = d[None]
    elif case == "nonfinite":
        d[0, 1] = float("nan")
    elif case == "contraction":
        s[0, 2] = 0.05
    elif case == "ground":
        s[0, 0] = 0.94
    elif case == "floor":
        floor = 0
    else:
        s = torch.tensor([[0.1, 0.9, 0], [0, 0, 0], [0, 0, 0]])
        d[0, 0] = 1e308
        floor = 0.05
    with pytest.raises(ValueError, match=message):
        dipole_weighted_overlap(s, d, minimum_ground_overlap=floor)


def test_mixing_fit_rejects_inadequate_data_and_unresolved_spokes():
    optical, truth = known_model()
    rng = torch.Generator().manual_seed(34)
    xyz = torch.tensor(h3plus_triangle()) + 0.025 * torch.randn(24, 3, 3, generator=rng)
    b = truth.link_vector(torch.tensor(h3plus_triangle()).expand_as(xyz), xyz).detach()
    with pytest.raises(ValueError, match="positions"):
        fit_h3plus_mixing(optical, xyz, b[:, 0])
    with pytest.raises(ValueError, match="finite and real"):
        fit_h3plus_mixing(optical, xyz, b.to(torch.complex128))
    with pytest.raises(ValueError, match="ill-conditioned"):
        fit_h3plus_mixing(optical, xyz[0].expand_as(xyz), b)
    with pytest.raises(ValueError, match="unresolved mixing"):
        fit_h3plus_mixing(optical, xyz, torch.zeros_like(b))
    with pytest.raises(ValueError, match="resolved ground-overlap"):
        fit_h3plus_mixing(optical, xyz, b * 100)


@torch.no_grad()
def test_invalid_model_and_endpoint_failures():
    _, model = known_model()
    x = torch.tensor(h3plus_triangle())
    y = torch.tensor(h3plus_triangle(0.875, 0.07, -0.03))
    with pytest.raises(ValueError, match="batch"):
        model.link_vector(x, y[None])
    model.coefficients[0] = 1
    with pytest.raises(ValueError, match="unresolved model"):
        model.link_vector(x, y)
    model.coefficients[0] = float("inf")
    with pytest.raises(ValueError, match="nonfinite mixing"):
        model(y)
    model.coefficients.zero_()
    model.optical.hamiltonian.scalar_coefficients[0, 0] = 1
    with pytest.raises(ValueError, match="not isolated"):
        model(x)
    model.optical.coefficients[0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite optical"):
        model(x)


def test_overlap_promotion_and_checkpoint_precision():
    s = torch.eye(3, dtype=torch.float16)
    result = dipole_weighted_overlap(s, torch.ones(3, 2, dtype=torch.float16))
    assert result.dtype == torch.float32 and result.norm() == 0
    optical, _ = known_model()
    with pytest.raises(ValueError, match="float64"):
        fit_h3plus_mixing(optical.float(), torch.ones(4, 3, 3), torch.ones(4, 3))
