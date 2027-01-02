"""Synthetic calibration and test splits for the local error warning."""

import runpy
from pathlib import Path

import numpy as np
import pytest

API = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/lih_calibration.py"))
calibrate, score = API["calibrate"], API["score"]


def test_calibration_stays_fixed_and_ranks_use_average_ties():
    frozen = calibrate([1, 2, 3], [1, 2, 9])
    result = score(frozen, [1, 1, 3], [1, 2, 7])
    assert frozen == {"scale": 2, "median": 2}
    assert result["passes"] is True
    assert result["raw"] == 0.5
    assert result["scaled"] == 0.2
    assert result["median"] == 0.6
    assert result["spearman"] == pytest.approx(np.sqrt(0.75))


@pytest.mark.parametrize(
    ("d", "e", "median", "rho"),
    [
        ([2, 1], [1, 2], 0, -1),
        ([1, 1], [1, 2], 0, None),
        ([1, 2], [1, 1], 0, None),
        ([2, 4], [1, 2], 10, 1),  # Ties the zero forecast.
        ([1, 3], [1, 2], 1, 1),  # Ties the median.
    ],
)
def test_both_strict_improvements_and_positive_rank_required(d, e, median, rho):
    result = score({"scale": 1, "median": median}, d, e)
    assert result["passes"] is False
    if rho is None:
        assert result["spearman"] is None
    else:
        assert result["spearman"] == pytest.approx(rho)


@pytest.mark.parametrize("bad", [[], [1, 2], [True], [1j], [[1]], [-1], [np.nan], [np.inf]])
def test_reject_unpaired_or_invalid_inputs(bad):
    with pytest.raises(ValueError):
        calibrate(bad, [1])
    with pytest.raises(ValueError):
        score({"scale": 1, "median": 2}, [1], bad)


def test_undefined_ratios_and_corrupt_calibration():
    with pytest.raises(ValueError, match="zero total calibration"):
        calibrate([0], [1])
    with pytest.raises(ValueError, match="zero total test"):
        score({"scale": 1, "median": 1}, [1], [0])
    for invalid in (-1, np.nan, [1, 2]):
        with pytest.raises(ValueError):
            score({"scale": invalid, "median": 1}, [1], [1])
