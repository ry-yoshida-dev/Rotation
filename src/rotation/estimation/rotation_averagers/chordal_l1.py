from dataclasses import dataclass, field
from typing import override

import numpy as np
from array_type import FloatArray

from ..convergence_criteria import ConvergenceCriteria
from ..median_refiner import MedianRefiner
from ..radial_profile import RadialProfile
from ..rotation_averager import RotationAverager
from .chordal_l2 import ChordalL2RotationAverager

_PROFILE = RadialProfile(
    distance=lambda angles: 2.0 * np.sin(0.5 * angles),
    slope=lambda angles: np.cos(0.5 * angles),
    curvature=lambda angles: -0.5 * np.sin(0.5 * angles),
)
"""``|R - R_i|_F = 2√2 sin(θ / 2)``, without the constant factor √2."""


@dataclass(frozen=True)
class ChordalL1RotationAverager(RotationAverager):
    """
    Chordal median, minimizing the weighted sum of chordal distances ``|R - R_i|_F``.

    Weiszfeld's algorithm as for the geodesic median, started from the chordal mean;
    see ``MedianRefiner``. Robust to outliers like the geodesic median, and rotations
    far from the estimate pull it even less.

    Parameters
    ----------
    criteria : ConvergenceCriteria, default ConvergenceCriteria()
        When to stop iterating. Rotations within ``criteria.tolerance`` radians of
        the estimate count as coinciding with it.
    """

    criteria: ConvergenceCriteria = field(default_factory=ConvergenceCriteria)

    @override
    def average(self, quaternions: FloatArray, weights: FloatArray) -> FloatArray:
        initial = ChordalL2RotationAverager().average(quaternions, weights)
        refiner = MedianRefiner(self.criteria, _PROFILE)
        return refiner.refine(quaternions, weights, initial)
