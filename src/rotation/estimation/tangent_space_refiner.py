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
    ``|v_i|`` give Weiszfeld's iteration for the geodesic median, which
    ``MedianRefiner`` completes.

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
            tangents = self.tangents(estimate, quaternions)
            factors = coefficients(tangents, weights)
            if float(np.sum(factors)) <= 0.0:
                break
            estimate, angle = self.move(estimate, tangents, factors)
            if angle < self.criteria.tolerance:
                break
        return estimate

    @staticmethod
    def tangents(estimate: FloatArray, quaternions: FloatArray) -> FloatArray:
        """
        Return the logarithms ``v_i = log(q⁻¹ q_i)`` of the rotations at the estimate, with shape (N, 3).

        Parameters
        ----------
        estimate : FloatArray
            Unit quaternion ``q`` with shape (4,).
        quaternions : FloatArray
            Unit quaternions ``q_i`` with shape (N, 4), of either sign.
        """
        return ExponentialMap.from_wxyz(
            UnitQuaternionAlgebra.relative(estimate, quaternions)
        )

    @staticmethod
    def move(
        estimate: FloatArray, tangents: FloatArray, factors: FloatArray
    ) -> tuple[FloatArray, float]:
        """
        Return the estimate moved by the weighted average of the tangent vectors, and the angle of that move.

        Parameters
        ----------
        estimate : FloatArray
            Unit quaternion with shape (4,).
        tangents : FloatArray
            Tangent vectors at the estimate with shape (N, 3).
        factors : FloatArray
            Averaging coefficients with shape (N,) and a positive sum.
        """
        step = factors @ tangents / float(np.sum(factors))
        moved = TangentSpaceRefiner.displace(estimate, step)
        return moved, float(ExponentialMap.angles(step))

    @staticmethod
    def displace(estimate: FloatArray, step: FloatArray) -> FloatArray:
        """
        Return the unit quaternion ``q exp(step)`` with shape (4,).

        Parameters
        ----------
        estimate : FloatArray
            Unit quaternion ``q`` with shape (4,).
        step : FloatArray
            Tangent vector at the estimate with shape (3,).
        """
        return UnitQuaternionAlgebra.normalize(
            UnitQuaternionAlgebra.multiply(estimate, ExponentialMap.to_wxyz(step))
        )
