"""Replay all fitted rotations and check actual FCI links under a common rigid motion."""

import json
import runpy
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from generaldia import H3PlusMixedModel, fit_h3plus_mixing
from generaldia.electronic_structure.fci_dipoles import FCIDipoleBackend
from generaldia.electronic_structure.h3plus_ci import h3plus_triangle

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = runpy.run_path(str(ROOT / "examples/20_h3plus_mixing.py"))
REPLAY = ROOT / "tests/goldens/h3plus_mixing_replay.json"


def test_alignment_and_geometry_split():
    pairs, paths = EXPERIMENT["split_geometries"]()
    keys = EXPERIMENT["geometry_keys"]
    assert len(keys(pairs[:, 0])) == 3
    assert len(keys(pairs[:, 1])) == 36
    heldout = np.concatenate(list(paths.values()))
    assert len(paths) == 6 and len(keys(heldout)) == len(heldout) == 96
    assert not keys(pairs.reshape(-1, 3, 3)) & keys(heldout[:, [1, 2, 0]] + 3)
    # Proper optimal alignment makes the cross-covariance positive symmetric.
    cross = heldout[:, :, :2].transpose(0, 2, 1) @ h3plus_triangle()[:, :2]
    np.testing.assert_allclose(cross, cross.transpose(0, 2, 1), atol=1e-12, rtol=0)
    assert np.linalg.eigvalsh(cross).min() > 0


@torch.no_grad()
def test_fit_and_predict_independent_closing_links_from_saved_physical_vectors():
    report = json.loads(REPLAY.read_text(encoding="utf-8"))
    pairs, paths = EXPERIMENT["split_geometries"]()
    assert report["gates"] == EXPERIMENT["GATES"]
    assert [r["basis"] for r in report["results"]] == ["sto-3g", "6-31g"]
    endpoints = torch.from_numpy(pairs[:, 1])
    last = torch.from_numpy(np.stack([p[-1] for p in paths.values()]))
    first = torch.from_numpy(np.stack([p[0] for p in paths.values()]))
    for basis in report["results"]:
        target = torch.tensor(basis["training_vectors_e_bohr"])
        truth = torch.tensor([basis["closing_vectors_e_bohr"][name] for name in paths]).transpose(
            0, 1
        )
        for (seed, optical), saved in zip(
            EXPERIMENT["optical_models"](basis["basis"]), basis["runs"], strict=True
        ):
            fit = fit_h3plus_mixing(optical, endpoints, target)
            assert seed == saved["seed"]
            torch.testing.assert_close(
                fit.model.coefficients, torch.tensor(saved["coefficients"]), atol=1e-11, rtol=0
            )
            assert fit.relative_error < report["gates"]["training_relative_error"]
            predicted = torch.stack(
                (fit.model.link_vector(last, first), fit.model.link_vector(first, last))
            )
            assert (predicted - truth).norm(dim=-1).max() < report["gates"][
                "max_component_error_e_bohr"
            ]
            assert torch.nn.functional.cosine_similarity(predicted, truth, dim=-1).min() > 0.98
            # In the unmixed frame the *same* model needs U_i^T U_j as connection.
            u_i, u_j = fit.model.rotation(last), fit.model.rotation(first)
            a = fit.model.a
            v = u_j.mT @ u_i @ a
            transported = (optical.transition_matrix(first) @ v.unsqueeze(-1)).squeeze(-1) / (
                v @ a
            )[:, None]
            torch.testing.assert_close(transported, predicted[0], atol=1e-12, rtol=0)


@pytest.mark.optional
@pytest.mark.parametrize("basis", ["sto-3g", "6-31g"])
def test_live_closure_physical_covariance_and_rejection_of_reversed_fit(basis):
    pyscf = pytest.importorskip("pyscf")
    old_threads = pyscf.lib.num_threads()
    _, paths = EXPERIMENT["split_geometries"]()
    xyz = paths["ellipse-0.86"]
    backend = FCIDipoleBackend(basis=basis, charge=1, n_states=4, conv_tol=1e-11)
    rotation = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    moved = xyz[:, [2, 0, 1]] @ rotation.T + np.array([0.2, -0.1, 0.4])
    try:
        pyscf.lib.num_threads(1)
        ref = EXPERIMENT["physical_loop"](backend, xyz, "original")
        transformed = EXPERIMENT["physical_loop"](backend, moved, "moved")
    finally:
        pyscf.lib.num_threads(old_threads)
    torch.testing.assert_close(
        transformed[-1], ref[-1] @ torch.tensor(rotation.T, dtype=torch.float64), atol=1e-8, rtol=0
    )
    # S† needs the opposite dipole. Simply negating the first traversal is incorrect.
    assert (ref[-1][0] + ref[-1][1]).abs().max() > 1e-6
    data = json.loads(REPLAY.read_text(encoding="utf-8"))
    saved = next(item for item in data["results"] if item["basis"] == basis)
    _, optical = next(EXPERIMENT["optical_models"](basis))
    model = H3PlusMixedModel(optical)
    with torch.no_grad():
        model.coefficients.copy_(torch.tensor(saved["runs"][0]["coefficients"]))
        flipped = deepcopy(model)
        flipped.coefficients.neg_()
    spectator = H3PlusMixedModel(optical)
    evaluate = EXPERIMENT["evaluate_path"]
    good = evaluate((model, flipped, spectator), ref, expected_phase=np.pi)
    bad = evaluate((flipped, model, spectator), ref, expected_phase=np.pi)
    assert good["pass"], good
    assert not bad["pass"] and not bad["checks"]["direction"]
    assert bad["checks"]["berry_phases"] and bad["checks"]["dev9_static_errors"]
