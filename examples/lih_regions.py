"""LiH geometry splits for the dev19 regional projection-loss experiment."""

import numpy as np

ORIGIN = 1.35
SPACING = 0.0125
STEP = 0.006


def _mirror(left, middle):
    """Reflect fractional grid indices about the fixed anchor at index 20."""
    return np.concatenate((left, middle, 40 - left[::-1]))


def score_centers():
    """Return the 45 fractional grid indices for the training proxy."""
    return _mirror(0.48 + 0.5 * np.arange(5), np.arange(3, 38))


def previous_lengths():
    """Reconstruct the dev17 and dev18 LiH scans in Å without loading any labels."""
    j = np.arange(12)
    ends = np.array([0.555, 1.085, 1.615, 2.145])

    def scan(indices, steps):
        sources = ORIGIN + SPACING * indices
        shifts = np.r_[0, steps, -np.asarray(steps)]
        return np.add.outer(shifts, sources).ravel()

    lengths = np.concatenate(
        (
            ORIGIN + SPACING * np.arange(41),
            scan(np.r_[2.36 + 3 * j, 3.36 + 3 * j], [0.012, 0.006, 0.003]),
            scan(1.67 + 3 * j, [0.006]),
            scan(2.735 + 1.5 * np.arange(24), [0.006, 0.012]),
            scan(_mirror(ends, []), [0.006]),
        )
    )
    return np.sort(lengths)


def probes():
    """Return fresh sources, signed targets in Å and the three source slices.

    The target axes are step, direction (minus then plus) and source. No
    source or target may coincide with an earlier geometry or proxy center.
    """
    index = _mirror(np.linspace(0.4813, 2.4813, 8), np.linspace(2.6131, 37.3869, 24))
    r = ORIGIN + SPACING * index
    targets = r + np.array([[[-STEP], [STEP]]])
    new = np.r_[r, targets.ravel()]
    old = previous_lengths()
    centers = ORIGIN + SPACING * score_centers()
    if (
        old.shape != (389,)
        or new.shape != (120,)
        or not np.isfinite(np.r_[old, new, centers]).all()
        or len(np.unique(np.r_[old, new].round(9))) != 509
        or np.intersect1d(centers.round(9), new.round(9)).size
        or new.min() <= ORIGIN
        or new.max() >= ORIGIN + 40 * SPACING
    ):
        raise ValueError("repeat or out-of-domain LiH regional probe")
    return r, targets, {"left": slice(0, 8), "interior": slice(8, 32), "right": slice(32, 40)}
