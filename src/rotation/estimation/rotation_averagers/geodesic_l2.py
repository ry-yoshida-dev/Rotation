from dataclasses import dataclass, field
from typing import override

from array_type import FloatArray

from ..convergence_criteria import ConvergenceCriteria
from ..rotation_averager import RotationAverager
from ..tangent_space_refiner import TangentSpaceRefiner
from .chordal_l2 import ChordalL2RotationAverager


@dataclass(frozen=True)
class GeodesicL2RotationAverager(RotationAverager):
    """
    Karcher (Fréchet) mean, minimizing the weighted sum of squared geodesic distances ``θ(R, R_i)²``.

    Gauss–Newton iteration in the tangent space, started from the chordal mean. It
    converges to the unique minimizer when the rotations lie within an open ball of
    radius π/2, typically in a few iterations.

    Parameters
    ----------
    criteria : ConvergenceCriteria, default ConvergenceCriteria()
        When to stop iterating.
    """

    criteria: ConvergenceCriteria = field(default_factory=ConvergenceCriteria)

    @override
    def average(self, quaternions: FloatArray, weights: FloatArray) -> FloatArray:
        initial = ChordalL2RotationAverager().average(quaternions, weights)
        return TangentSpaceRefiner(self.criteria).refine(
            quaternions, weights, initial, self._coefficients
        )

    @staticmethod
    def _coefficients(_tangents: FloatArray, weights: FloatArray) -> FloatArray:
        return weights
