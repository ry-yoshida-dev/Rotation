from dataclasses import dataclass, field
from typing import override

import numpy as np
from array_type import FloatArray

from ...algebra import ExponentialMap
from ...algebra.vector_products import vector_norms
from ..convergence_criteria import ConvergenceCriteria
from ..rotation_averager import RotationAverager
from ..tangent_space_refiner import TangentSpaceRefiner
from .chordal_l2 import ChordalL2RotationAverager


@dataclass(frozen=True)
class GeodesicL1RotationAverager(RotationAverager):
    """
    Geodesic median, minimizing the weighted sum of geodesic distances ``θ(R, R_i)``.

    Weiszfeld's algorithm on SO(3) (Hartley, Aftab, and Trumpf, 2011), started from
    the chordal mean, with the correction of Vardi and Zhang (2000) for an estimate
    that lands on one of the rotations, so that it converges even when the median
    is one of them. Robust to outliers, which pull the estimate with a bounded
    force, at the cost of linear convergence.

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
        return TangentSpaceRefiner(self.criteria).refine(
            quaternions, weights, initial, self._coefficients
        )

    def _coefficients(self, tangents: FloatArray, weights: FloatArray) -> FloatArray:
        distances = ExponentialMap.angles(tangents)
        is_away = distances > self.criteria.tolerance
        factors: FloatArray = np.where(
            is_away, weights / np.where(is_away, distances, 1.0), 0.0
        )
        coinciding_weight = float(np.sum(weights[~is_away]))
        if coinciding_weight == 0.0:
            return factors
        # The pull of the other rotations must exceed the weight sitting at the estimate
        # for it to move; otherwise the estimate is the median.
        pull = float(vector_norms(factors @ tangents))
        if pull <= coinciding_weight:
            return np.zeros_like(factors)
        damping = (
            float(np.sum(factors)) * coinciding_weight / (pull - coinciding_weight)
        )
        return np.where(is_away, factors, damping * weights / coinciding_weight)
