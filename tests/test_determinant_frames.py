"""Check spin, residuals and state dimensions for small all-electron FCI frames."""

import numpy as np
import pytest

from generaldia.electronic_structure.determinant_frames import determinant_frame
from generaldia.electronic_structure.h3plus_frames import two_electron_frame

XYZ = np.array([[0, 0, -0.8], [0, 0, 0.8]])


@pytest.fixture
def serial_pyscf():
    pyscf = pytest.importorskip("pyscf")
    old = pyscf.lib.num_threads()
    try:
        pyscf.lib.num_threads(1)
        yield
    finally:
        pyscf.lib.num_threads(old)


def test_invalid_parameters_stop_before_optional_import():
    valid = dict(atomic_numbers=[3, 1], xyz=XYZ, basis="sto-3g", charge=0, n_states=5)
    for key, invalid in {
        "atomic_numbers": ([0, 1], [1.5, 1], [3, 2], [True, True]),
        "xyz": (XYZ.astype(complex), XYZ * np.nan, XYZ[:1], XYZ[[0, 0]]),
        "basis": (None, "unsupported"),
        "charge": (True, 0.0, 1),
        "n_states": (False, 0, 2.0),
    }.items():
        for value in invalid:
            with pytest.raises(ValueError):
                determinant_frame(**{**valid, key: value})


@pytest.mark.optional
def test_dimension_guards(serial_pyscf):
    with pytest.raises(ValueError, match="singlets"):
        determinant_frame([1, 1], XYZ, "sto-3g", charge=0, n_states=4)
    with pytest.raises(ValueError, match="eleven"):
        determinant_frame([3, 3], XYZ, "6-31g", charge=2, n_states=1)


@pytest.mark.optional
@pytest.mark.parametrize(("basis", "m", "d"), [("sto-3g", 6, 15), ("6-31g", 11, 55)])
def test_lih_spin_pure_degenerate_subspace(serial_pyscf, basis, m, d):
    f = determinant_frame([3, 1], XYZ, basis, charge=0, n_states=5)
    assert f.mol.nelec == (2, 2)
    assert f.mo.shape == (m, m)
    assert f.roots.shape == (5, d, d)
    assert (np.diff(f.energies) >= 0).all()
    assert abs(f.energies[2] - f.energies[3]) < 1e-9
    assert np.diff(f.energies)[[0, 1, 3]].min() > 1e-2
    assert abs(f.spin_square).max() <= 1e-7
    assert f.residuals.max() <= 1e-7
    flat = f.roots.reshape(5, -1)
    np.testing.assert_allclose(flat @ flat.T, np.eye(5), atol=1e-9, rtol=0)
    for array in (f.mo, f.energies, f.roots, f.residuals, f.spin_square):
        assert not array.flags.writeable


@pytest.mark.optional
@pytest.mark.parametrize("k", [1, 3])
def test_two_electron_limit_matches_ao_product_diagonalization(serial_pyscf, k):
    ref = two_electron_frame([2, 1], XYZ / 2, "sto-3g", charge=1)
    f = determinant_frame([2, 1], XYZ / 2, "sto-3g", charge=1, n_states=k)
    np.testing.assert_allclose(f.energies, ref.energies[:k], atol=1e-10, rtol=0)
    ao_states = (f.mo @ f.roots @ f.mo.T).reshape(k, -1).T
    np.testing.assert_allclose(abs(ao_states), abs(ref.coefficients[:, :k]), atol=1e-9, rtol=0)


@pytest.mark.optional
@pytest.mark.parametrize(
    "failure,match",
    [
        ("rhf", "RHF"),
        ("mo", "orbitals"),
        ("fci", "converge"),
        ("spin", "non-singlet"),
        ("missing", "solver array"),
        ("nonfinite", "solver array"),
        ("norm", "nonorthonormal"),
        ("residual", "eigen-residual"),
    ],
)
def test_inconsistent_solver_data_stop_calculation(serial_pyscf, monkeypatch, failure, match):
    from pyscf import fci, scf

    rhf = scf.hf.RHF.kernel
    kernel = fci.direct_spin0.FCI.kernel

    def modify_rhf(self, *args, **kwargs):
        e = rhf(self, *args, **kwargs)
        if failure == "rhf":
            self.converged = False
        if failure == "mo":
            self.mo_coeff[:, 0] *= 2
        return e

    def modify_fci(self, *args, **kwargs):
        energies, roots = kernel(self, *args, **kwargs)
        if failure == "fci":
            self.converged = [True, False]
        if failure == "missing":
            roots = roots[:-1]
        if failure == "nonfinite":
            energies[0] = np.nan
        if failure == "norm":
            roots[1] = roots[0]
        if failure == "residual":
            energies[0] += 1e-5
        return energies, roots

    monkeypatch.setattr(scf.hf.RHF, "kernel", modify_rhf)
    monkeypatch.setattr(fci.direct_spin0.FCI, "kernel", modify_fci)
    if failure == "spin":
        monkeypatch.setattr(fci.direct_spin0.FCI, "spin_square", lambda *_: (6.0, 5.0))
    with pytest.raises(RuntimeError, match=match):
        determinant_frame([1, 1], XYZ / 2, "sto-3g", charge=0, n_states=2)
