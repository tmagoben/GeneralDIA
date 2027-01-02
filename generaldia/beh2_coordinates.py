"""BeH2 stretches and a signed planar bend in a fixed Cartesian frame."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .frame_transport import _real


def _parameters(
    symmetric: float, asymmetric: float, bend: float, reference: float
) -> tuple[float, float, float, float]:
    """Check the physical chart before constructing positions or derivatives."""
    try:
        with np.errstate(over="raise", invalid="raise"):
            s, a, b, r = map(_real, (symmetric, asymmetric, bend, reference))
            if any(x.ndim for x in (s, a, b, r)):
                raise ValueError("expected scalar displacements and reference length")
            if r <= 0 or abs(b) >= np.pi:
                raise ValueError("expected positive reference length and |bend| < pi radians")
            mean = r + s
            if mean <= abs(a):
                raise ValueError("both Be-H lengths must be positive")
            return mean + a, mean - a, np.sin(b / 2), np.cos(b / 2)
    except FloatingPointError as exc:
        raise ValueError("nonfinite BeH2 coordinate or bond length") from exc


def beh2_geometry(
    symmetric: float, asymmetric: float, bend: float, *, reference: float = 1.33
) -> NDArray[np.float64]:
    """Return (Be, H1, H2) rows of Cartesian positions in Å, shape (3, 3).

    Be stays at the origin. The two distances in Å are reference + symmetric
    plus and minus asymmetric, respectively. H1 points toward negative z and
    H2 toward positive z. A positive bend turns both toward positive x by
    half the supplied angle in radians. The H-Be-H angle is pi - abs(bend).
    This fixed xz plane samples one bending direction at linearity.

    Raise ValueError unless all inputs are finite real scalars, reference
    and both bond lengths are positive and abs(bend) < pi.
    """
    r1, r2, x, z = _parameters(symmetric, asymmetric, bend, reference)
    return np.array([[0, 0, 0], [r1 * x, 0, -r1 * z], [r2 * x, 0, r2 * z]])


def beh2_jacobian(
    symmetric: float, asymmetric: float, bend: float, *, reference: float = 1.33
) -> NDArray[np.float64]:
    """Differentiate beh2_geometry with respect to its three displacements.

    Return shape (3, 3, 3) with axes (symmetric/asymmetric/bend, atom, xyz).
    Stretch rows are dimensionless, the bend row has units Å per radian.
    The signed tangent remains defined at zero bend. The same input and
    domain checks as for beh2_geometry apply.
    """
    r1, r2, x, z = _parameters(symmetric, asymmetric, bend, reference)
    return np.array(
        [
            [[0, 0, 0], [x, 0, -z], [x, 0, z]],
            [[0, 0, 0], [x, 0, -z], [-x, 0, -z]],
            [[0, 0, 0], [r1 * z / 2, 0, r1 * x / 2], [r2 * z / 2, 0, -r2 * x / 2]],
        ]
    )
