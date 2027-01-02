"""Independent coordinate, measure and sine-box propagation checks for BeH2."""

import numpy as np
import pytest

from generaldia.beh2_dynamics import (
    AUTIME,
    BOHR,
    MBE,
    MH,
    SinePlane,
    coordinates,
    inverse,
    masses,
)


def test_masses_from_lab_tangents_and_coordinate_jacobian():
    # Atomic order Be, H1, H2. Remove the center-of-mass velocity from each
    # lab-frame tangent, then compute the mass metric by Cartesian contraction.
    for mh, mbe in ((MH, MBE), (1.5, 8.0)):
        m = np.array([mbe, mh, mh])
        dx = np.array([[[0, 0], [0, -1], [0, 1]], [[0, 0], [1, 0], [1, 0]]], float)
        dx -= np.average(dx, axis=1, weights=m)[:, None]
        metric = np.einsum("aij,i,bij->ab", dx, m, dx)
        np.testing.assert_allclose(np.diag(masses(mh, mbe)), metric, rtol=1e-14, atol=1e-14)

    for r, b in ((1.32, 0.0), (1.1, -0.35), (1.56, 0.45)):
        u, v = inverse(r, b)
        assert np.sign(v) == np.sign(b)
        np.testing.assert_allclose(coordinates(u, v), [r, b], atol=1e-14, rtol=0)
        jac = np.column_stack(
            [
                (np.array(inverse(r + dr, b + db)) - inverse(r - dr, b - db)) / 2e-5
                for dr, db in 1e-5 * np.eye(2)
            ]
        )
        assert np.linalg.det(jac) == pytest.approx(r / 2, abs=1e-10)


def test_probability_measure_preserves_original_density_widths():
    u = np.linspace(0.89, 1.81, 115)
    v = np.linspace(-0.88, 0.88, 125)
    box = SinePlane(u, v, np.zeros((u.size, v.size)))
    psi = box.gaussian()
    p = np.abs(psi) ** 2
    assert p.sum() == pytest.approx(1, abs=2e-14)
    for q, mean, sigma in ((box.R, 1.35, 0.028), (np.rad2deg(box.b), 4, 6)):
        assert np.sum(p * q) == pytest.approx(mean, abs=2e-11)
        assert np.sqrt(np.sum(p * (q - mean) ** 2)) == pytest.approx(sigma, abs=2e-11)
    # Gaussian overlap with its reflected copy in the physical angle.
    assert np.vdot(psi, psi[:, ::-1]) == pytest.approx(np.exp(-(4**2) / (2 * 6**2)), abs=1e-11)


def sine_basis(nodes, mass):
    # Construct H directly from analytic hard-wall states, without invoking a DST.
    n = len(nodes)
    j = np.arange(1, n + 1)
    length = (nodes[-1] - nodes[0]) * (n + 1) / (n - 1) / BOHR
    eigenvalues = (np.pi * j / length) ** 2 / (2 * mass)
    basis = np.sqrt(2 / (n + 1)) * np.sin(np.pi * np.outer(j, j) / (n + 1))
    return (basis * eigenvalues) @ basis.T


def test_coupled_potential_against_full_hamiltonian():
    u = np.linspace(1.0, 1.42, 8)
    v = np.linspace(-0.21, 0.21, 7)
    x, y = np.meshgrid((u - 1.21) / 0.21, v / 0.21, indexing="ij")
    potential = 0.04 * x**2 + (0.045 + 0.015 * x) * y**2
    box = SinePlane(u, v, potential)
    hu = sine_basis(u, 2 * MH)
    hv = sine_basis(v, 1 / (1 / (2 * MH) + 1 / MBE))
    h = np.kron(hu, np.eye(len(v))) + np.kron(np.eye(len(u)), hv) + np.diag(potential.ravel())
    e, q = np.linalg.eigh(h)
    psi = np.exp(-(x**2) - 2 * y**2 + 1j * (x - 0.3 * y))
    psi /= np.linalg.norm(psi)
    initial = psi.ravel().copy()
    assert box.energy(psi) == pytest.approx(np.vdot(initial, h @ initial).real, abs=1e-14)
    t = 0.16
    exact = q @ (np.exp(-1j * e * t / AUTIME) * (q.T @ initial))
    errors = []
    for n in (8, 16):
        step = box.stepper(t / n)
        state = psi.copy()
        for _ in range(n):
            state = step(state)
        errors.append(np.linalg.norm(state.ravel() - exact))
        assert np.linalg.norm(state) == pytest.approx(1, abs=2e-13)
        back = box.stepper(-t / n)
        for _ in range(n):
            state = back(state)
        np.testing.assert_allclose(state.ravel(), initial, atol=2e-13, rtol=0)
    assert errors[1] < 1e-9
    assert 14 < errors[0] / errors[1] < 18  # fourth-order global convergence


def test_bad_coordinate_mass_and_step_inputs():
    u = np.linspace(1, 2, 10)
    v = np.linspace(-0.5, 0.5, 11)
    z = np.zeros((10, 11))
    for m in (0, -1, np.inf, np.nan):
        with pytest.raises(ValueError):
            masses(m, MBE)
        with pytest.raises(ValueError):
            masses(MH, m)
    for a, b, potential in (
        (u[:1], v, z[:1]),
        (u - 1, v, z),
        (u, v**3, z),
        (u, v, z.T),
        (u, v, z + np.nan),
    ):
        with pytest.raises(ValueError):
            SinePlane(a, b, potential)
    box = SinePlane(u, v, z)
    for dt in (0, np.nan):
        with pytest.raises(ValueError):
            box.stepper(dt)
    for kwargs in ({"sb": 0}, {"sr": -1}, {"b0": 180}, {"r0": 100.0}):
        with pytest.raises(ValueError):
            box.gaussian(**kwargs)
    for state in (z.T, z + np.nan):
        with pytest.raises(ValueError):
            box.energy(state)
        with pytest.raises(ValueError):
            box.stepper(0.01)(state)
