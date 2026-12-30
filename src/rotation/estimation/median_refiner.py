from dataclasses import dataclass

import numpy as np
from array_type import FloatArray

from ..algebra import ExponentialMap, UnitQuaternionAlgebra
from ..algebra.vector_products import vector_norms
from .convergence_criteria import ConvergenceCriteria
from .radial_profile import RadialProfile
from .tangent_space_refiner import TangentSpaceRefiner

_CONVEXITY_TOLERANCE = 1e-9
"""Ratio of the extreme eigenvalues of the Hessian below which the Newton step is not trusted."""

_TIE_TOLERANCE = 1e-12
"""Relative difference between sums of distances that rounding explains."""


@dataclass(frozen=True)
class MedianRefiner:
    """
    Refinement of a median rotation, minimizing ``Σ w_i ρ(θ_i)`` over the angles ``θ_i`` to the rotations.

    Weiszfeld's algorithm in the tangent space (Hartley, Aftab, and Trumpf, 2011)
    averages the logarithms ``v_i`` with coefficients ``w_i ρ'(θ_i) / θ_i``. It
    never increases the sum but converges slowly, so each update takes the Newton
    step instead wherever that lowers the sum at least as much.

    Neither step reaches a median that is one of the rotations, which is common with
    few or unequally weighted rotations. The rotation nearest to the estimate is
    therefore tested for being the median by the condition of Vardi and Zhang (2000):
    the pull ``|Σ w_i ρ'(θ_i) v_i / θ_i|`` of the other rotations does not exceed its
    own weight. Their correction also moves an estimate off a rotation that is not
    the median.

    Parameters
    ----------
    criteria : ConvergenceCriteria
        When to stop iterating. Rotations within ``criteria.tolerance`` of the
        estimate count as coinciding with it.
    profile : RadialProfile
        The distance ``ρ`` and its derivatives.
    """

    criteria: ConvergenceCriteria
    profile: RadialProfile

    def refine(
        self, quaternions: FloatArray, weights: FloatArray, initial: FloatArray
    ) -> FloatArray:
        """
        Return the refined median as a unit quaternion with shape (4,).

        Parameters
        ----------
        quaternions : FloatArray
            Unit quaternions with shape (N, 4), of either sign.
        weights : FloatArray
            Non-negative weights with shape (N,) and a positive sum.
        initial : FloatArray
            Starting estimate, a unit quaternion with shape (4,).
        """
        is_weighted = weights > 0.0
        quaternions, weights = quaternions[is_weighted], weights[is_weighted]
        tested: set[int] = set()
        estimate = initial
        for _ in range(self.criteria.max_iterations):
            tangents = TangentSpaceRefiner.tangents(estimate, quaternions)
            factors = self._coefficients(tangents, weights)
            if not np.any(factors):
                break
            moved, angle = TangentSpaceRefiner.move(estimate, tangents, factors)
            nearest = int(np.argmin(ExponentialMap.angles(tangents)))
            if nearest not in tested:
                tested.add(nearest)
                candidate = quaternions[nearest, ...]
                if self._is_median(candidate, quaternions, weights):
                    # Every rotation between two equal ones ties; the middle one is stationary.
                    is_tied = self._objective(estimate, quaternions, weights) <= (
                        1.0 + _TIE_TOLERANCE
                    ) * self._objective(candidate, quaternions, weights)
                    is_settled = angle < self.criteria.tolerance
                    return estimate if is_settled and is_tied else candidate
            step = self._newton_step(tangents, weights)
            if step is not None:
                candidate = TangentSpaceRefiner.displace(estimate, step)
                limit = self._objective(moved, quaternions, weights)
                if self._objective(candidate, quaternions, weights) <= limit:
                    moved, angle = candidate, float(ExponentialMap.angles(step))
            estimate = moved
            if angle < self.criteria.tolerance:
                break
        return estimate

    def _is_median(
        self, candidate: FloatArray, quaternions: FloatArray, weights: FloatArray
    ) -> bool:
        tangents = TangentSpaceRefiner.tangents(candidate, quaternions)
        return not np.any(self._coefficients(tangents, weights))

    def _objective(
        self, estimate: FloatArray, quaternions: FloatArray, weights: FloatArray
    ) -> float:
        angles = UnitQuaternionAlgebra.angles(
            UnitQuaternionAlgebra.relative(estimate, quaternions)
        )
        return float(weights @ self.profile.distance(angles))

    def _newton_step(
        self, tangents: FloatArray, weights: FloatArray
    ) -> FloatArray | None:
        """
        Return the Newton step (3,), or ``None`` where the objective is not smooth or not convex.

        The Hessian of ``ρ(θ)`` at a relative rotation by ``θ`` about ``u`` is
        ``ρ'' u uᵀ + (ρ' / 2) cot(θ / 2) (I - u uᵀ)``.
        """
        angles = ExponentialMap.angles(tangents)
        if not np.all(angles > self.criteria.tolerance):
            return None
        axes = tangents / angles[:, np.newaxis]
        slopes = weights * self.profile.slope(angles)
        across = 0.5 * slopes / np.tan(0.5 * angles)
        along = weights * self.profile.curvature(angles) - across
        hessian = (along[:, np.newaxis] * axes).T @ axes + np.sum(across) * np.eye(3)
        eigenvalues = np.linalg.eigvalsh(hessian)
        if not eigenvalues[0] > _CONVEXITY_TOLERANCE * eigenvalues[2]:
            return None
        step: FloatArray = np.linalg.solve(hessian, slopes @ axes)
        return step

    def _coefficients(self, tangents: FloatArray, weights: FloatArray) -> FloatArray:
        """Return the averaging coefficients (N,), all zero when the estimate is the median."""
        distances = ExponentialMap.angles(tangents)
        is_away = distances > self.criteria.tolerance
        factors: FloatArray = np.where(
            is_away,
            weights * self.profile.slope(distances) / np.where(is_away, distances, 1.0),
            0.0,
        )
        coinciding_weight = float(np.sum(weights[~is_away]))
        if coinciding_weight == 0.0:
            return factors
        pull = float(vector_norms(factors @ tangents))
        if pull <= coinciding_weight:
            return np.zeros_like(factors)
        damping = (
            float(np.sum(factors)) * coinciding_weight / (pull - coinciding_weight)
        )
        return np.where(is_away, factors, damping * weights / coinciding_weight)
