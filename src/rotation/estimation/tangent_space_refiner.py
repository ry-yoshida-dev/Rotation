from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from array_type import FloatArray

from ..algebra import ExponentialMap, UnitQuaternionAlgebra
from .convergence_criteria import ConvergenceCriteria


@dataclass(frozen=True)
class TangentSpaceRefiner:
    """
    Fixed-point refinement of a mean rotation in the tangent space at the current estimate.

    Each update maps every rotation to the tangent space at the estimate with the
    logarithm, ``v_i = log(q⁻¹ q_i)``, takes the weighted average
    ``Σ a_i v_i / Σ a_i`` with coefficients ``a_i`` chosen by the caller from the
    tangent vectors, and moves the estimate by its exponential. Coefficients equal to
    the weights give the Karcher mean iteration; weights divided by the distances
    ``|v_i|`` give Weiszfeld's iteration for the geodesic median.

    Parameters
    ----------
    criteria : ConvergenceCriteria
        When to stop.
    """

    criteria: ConvergenceCriteria

    def refine(
        self,
        quaternions: FloatArray,
        weights: FloatArray,
        initial: FloatArray,
        coefficients: Callable[[FloatArray, FloatArray], FloatArray],
    ) -> FloatArray:
        """
        Return the refined mean as a unit quaternion with shape (4,).

        Parameters
        ----------
        quaternions : FloatArray
            Unit quaternions with shape (N, 4), of either sign.
        weights : FloatArray
            Non-negative weights with shape (N,).
        initial : FloatArray
            Starting estimate, a unit quaternion with shape (4,).
        coefficients : Callable[[FloatArray, FloatArray], FloatArray]
            Maps the tangent vectors (N, 3) and the weights (N,) to the averaging
            coefficients (N,). Rotations whose coefficient is zero do not move the
            estimate; when every coefficient is zero, the estimate has converged.
        """
        estimate = initial
        for _ in range(self.criteria.max_iterations):
            relative = UnitQuaternionAlgebra.multiply(
                UnitQuaternionAlgebra.conjugate(estimate), quaternions
            )
            tangents = ExponentialMap.from_wxyz(relative)
            factors = coefficients(tangents, weights)
            total = float(np.sum(factors))
            if total <= 0.0:
                break
            step = factors @ tangents / total
            estimate = UnitQuaternionAlgebra.normalize(
                UnitQuaternionAlgebra.multiply(estimate, ExponentialMap.to_wxyz(step))
            )
            if float(ExponentialMap.angles(step)) < self.criteria.tolerance:
                break
        return estimate
