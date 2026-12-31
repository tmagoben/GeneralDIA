"""Replay optical checkpoints without a solver and exercise the live two-basis fit."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest
import torch

from generaldia import H3PlusOpticalModel, closed_loop_overlaps, wilson_loop

ROOT = Path(__file__).resolve().parents[1]
DRIVER = runpy.run_path(str(ROOT / "examples/19_learned_h3plus_optics.py"))
GOLDENS = ROOT / "tests/goldens"


def test_optical_split_has_no_symmetry_duplicates():
    training, paths = DRIVER["split_geometries"]()
    heldout = np.concatenate(list(paths.values()))
    keys = DRIVER["geometry_keys"]
    assert len(keys(training)) == len(training) == 36
    assert len(keys(heldout)) == len(heldout) == 98
    assert not keys(training) & keys(heldout[:, [1, 2, 0]] + 4.0)


def restore_model(run):
    model = H3PlusOpticalModel()
    assert set(run["coefficients"]) == set(dict(model.named_parameters()))
    with torch.no_grad():
        for name, param in model.named_parameters():
            value = torch.tensor(run["coefficients"][name], dtype=param.dtype)
            assert value.shape == param.shape
            param.copy_(value)
    return model


@torch.no_grad()
def test_both_optical_alignments_pass_the_same_berry_phase_checks():
    # The wrong alignment exchanges the excited eigenlines. Both carry
    # the same Berry phase on these loops, so topology cannot decide.
    _, paths = DRIVER["split_geometries"]()
    evidence = json.loads((GOLDENS / "h3plus_learned_optics.json").read_text())
    for basis in evidence["results"]:
        for run in basis["runs"]:
            model = restore_model(run)
            for flipped in (False, True):
                if flipped:
                    model.hamiltonian.splitting_coefficients.neg_()
                for name, xyz in paths.items():
                    if name == "centers":
                        continue
                    expected = 0 if name.startswith("displaced") else np.pi
                    h = model.hamiltonian.from_positions(torch.from_numpy(xyz))
                    energy, frame = torch.linalg.eigh(h)
                    assert (
                        torch.diff(energy, dim=-1).min() >= DRIVER["GATES"]["minimum_split_hartree"]
                    )
                    for state in (1, 2):
                        links = closed_loop_overlaps(frame[:, :, state : state + 1])
                        loop = wilson_loop(links, minimum_link_singular_value=0.65)
                        assert abs(loop.berry_phase) == pytest.approx(expected, abs=1e-10)


@torch.no_grad()
def test_fitted_models_predict_archived_dev8_tensors_and_oscillators():
    evidence = json.loads((GOLDENS / "h3plus_learned_optics.json").read_text())
    optical = json.loads((GOLDENS / "h3plus_transition_band_reference.json").read_text())
    assert evidence["gates"] == DRIVER["GATES"]
    assert [b["basis"] for b in evidence["results"]] == ["sto-3g", "6-31g"]
    for basis, ref in zip(evidence["results"], optical["results"], strict=True):
        assert basis["basis"] == ref["basis"]
        assert [r["seed"] for r in basis["runs"]] == [0, 7, 23]
        rows = ref["geometries"]
        xyz = torch.tensor([r["positions_angstrom"] for r in rows])
        q_ref = torch.tensor([r["oracle_line_tensor_e2_bohr2"] for r in rows])
        f_ref = torch.tensor([r["oracle_oscillator_sum"] for r in rows])
        for run in basis["runs"]:
            model = restore_model(run)
            q, f = model(xyz)
            assert (q - q_ref).abs().max() <= DRIVER["GATES"]["line_tensor_max_e2_bohr2"]
            assert (f - f_ref).abs().max() <= DRIVER["GATES"]["oscillator_max"]
            model.hamiltonian.splitting_coefficients.neg_()
            flipped_q, flipped_f = model(xyz)
            torch.testing.assert_close(flipped_q, q, atol=1e-12, rtol=0)
            assert (flipped_f - f_ref).abs().max() > DRIVER["GATES"]["oscillator_max"]
            assert flipped_f[0] == pytest.approx(float(f[0]), abs=1e-12)


@pytest.mark.optional
@pytest.mark.parametrize("basis", ["sto-3g", "6-31g"])
def test_live_h3plus_optical_alignment(basis):
    pyscf = pytest.importorskip("pyscf")
    previous = pyscf.lib.num_threads()
    try:
        pyscf.lib.num_threads(1)
        result = DRIVER["run_benchmark"](basis)
    finally:
        pyscf.lib.num_threads(previous)
    assert result["pass"], result
    assert result["training_shapes"] == 36 and result["heldout_shapes"] == 98
    assert [run["seed"] for run in result["runs"]] == [0, 7, 23]
    for run in result["runs"]:
        assert run["training_centered_mae"]["selected"] < run["training_centered_mae"]["flipped"]
        assert len(run["paths"]) == 7
        for name, path in run["paths"].items():
            assert path["flipped"]["line_tensor_change_e2_bohr2"] <= 1e-12
            if name == "centers":
                assert path["resolved_line_max_e2_bohr2"] is None
                assert path["flipped"]["oscillator_max"] <= DRIVER["GATES"]["oscillator_max"]
            else:
                assert path["resolved_line_max_e2_bohr2"] is not None
                assert path["flipped"]["oscillator_max"] > DRIVER["GATES"]["oscillator_max"]
