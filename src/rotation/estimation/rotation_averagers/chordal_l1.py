import math
from dataclasses import dataclass, field
from typing import override

import numpy as np
from array_type import FloatArray

from ...algebra import UnitQuaternionAlgebra
from ...algebra.vector_products import vector_norms
from ..convergence_criteria import ConvergenceCriteria
from ..rotation_averager import RotationAverager
from .chordal_l2 import ChordalL2RotationAverager


@dataclass(frozen=True)
class ChordalL1RotationAverager(RotationAverager):
    """
    Chordal median, minimizing the weighted sum of chordal distances ``|R - R_i|_F``.

    Weiszfeld's algorithm as iteratively reweighted chordal means (Hartley, Aftab,
    and Trumpf, 2011): each update is the closed-form chordal L2 mean with the
    weights divided by the current distances, which never increases the objective.
    It starts from the chordal mean. Robust to outliers like the geodesic median,
    with closed-form updates instead of logarithms and exponentials.

    Parameters
    ----------
    criteria : ConvergenceCriteria, default ConvergenceCriteria()
        When to stop iterating. Rotations within ``criteria.tolerance`` radians of
        the estimate count as at that distance, which bounds their weight.
    """

    criteria: ConvergenceCriteria = field(default_factory=ConvergenceCriteria)

    @override
    def average(self, quaternions: FloatArray, weights: FloatArray) -> FloatArray:
        chordal = ChordalL2RotationAverager()
        estimate = chordal.average(quaternions, weights)
        # |R - R_i|_F = 2√2 sin(θ_i / 2), and sin(θ_i / 2) is the length of the
        # vector part of the relative unit quaternion; the constant factor cancels.
        floor = math.sin(0.5 * self.criteria.tolerance)
        for _ in range(self.criteria.max_iterations):
            relative = UnitQuaternionAlgebra.relative(estimate, quaternions)
            distances = vector_norms(relative[:, 1:])
            updated = chordal.average(
                quaternions, weights / np.maximum(distances, floor)
            )
            step = float(
                UnitQuaternionAlgebra.angles(
                    UnitQuaternionAlgebra.relative(estimate, updated)
                )
            )
            estimate = updated
            if step < self.criteria.tolerance:
                break
        return estimate
