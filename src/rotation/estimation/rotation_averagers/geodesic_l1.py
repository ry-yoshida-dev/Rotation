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
    distance=lambda angles: angles, slope=np.ones_like, curvature=np.zeros_like
)
"""The geodesic distance is the angle itself."""


@dataclass(frozen=True)
class GeodesicL1RotationAverager(RotationAverager):
    """
    Geodesic median, minimizing the weighted sum of geodesic distances ``θ(R, R_i)``.

    Weiszfeld's algorithm on SO(3) (Hartley, Aftab, and Trumpf, 2011), started from
    the chordal mean; see ``MedianRefiner``. Robust to outliers, which pull the
    estimate with a bounded force.

    Parameters
    ----------
    criteria : ConvergenceCriteria, default ConvergenceCriteria()
        When to stop iterating. Rotations within ``criteria.tolerance`` of the
        estimate count as coinciding with it.
    """

    criteria: ConvergenceCriteria = field(default_factory=ConvergenceCriteria)

    @override
    def average(self, quaternions: FloatArray, weights: FloatArray) -> FloatArray:
        initial = ChordalL2RotationAverager().average(quaternions, weights)
        refiner = MedianRefiner(self.criteria, _PROFILE)
        return refiner.refine(quaternions, weights, initial)
