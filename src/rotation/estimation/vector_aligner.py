import math
from collections.abc import Sequence
from typing import cast

import numpy as np
from array_type import FloatArray

from ..algebra import (
    NearestRotationSolver,
    ShortestArc,
    SpecialOrthogonalAlgebra,
    UnitQuaternionAlgebra,
)
from ..algebra.evaluation_path import row_slices
from ..algebra.polynomial import RingElement
from ..algebra.vector_products import dot_products, matrix_vector_products, vector_norms


class VectorAligner:
    """
    Solutions of Wahba's problem: the rotation ``R`` minimizing ``Σ w_i |t_i - R s_i|²``.

    Every method takes stacks of problems, vectors with shape (..., M, 3) and weights
    with shape (..., M), and solves all of them at once.

    The optimum maximizes ``trace(Rᵀ B)`` for the attitude profile matrix
    ``B = Σ w_i t_i s_iᵀ``, so it is the rotation closest to ``B``. It is unique when
    ``B`` has rank 2 or more. When every pair is collinear (``B`` of rank 1), all
    rotations that turn the common source direction into the common target direction
    are optimal, and when ``B`` vanishes, every rotation is; in both cases the optimal
    rotation of smallest angle is returned: the shortest arc between the directions,
    or the identity. This also covers a single pair.
    """

    @staticmethod
    def attitude_profiles(
        sources: FloatArray, targets: FloatArray, weights: FloatArray
    ) -> FloatArray:
        """
        Return ``B = Σ w_i t_i s_iᵀ`` for each problem, with shape (..., 3, 3).

        Parameters
        ----------
        sources : FloatArray
            Vectors before the rotation with shape (..., M, 3).
        targets : FloatArray
            Vectors after the rotation with shape (..., M, 3).
        weights : FloatArray
            Non-negative weights with shape (..., M).
        """
        if sources.ndim == 2:
            # Chunks keep the weighted copy in cache, so long inputs are read once.
            profile = np.zeros((3, 3))
            for rows in row_slices(len(sources)):
                profile += (weights[rows, np.newaxis] * targets[rows]).T @ sources[rows]
            return profile
        weighted = weights[..., np.newaxis] * targets
        return cast(FloatArray, np.matmul(np.swapaxes(weighted, -1, -2), sources))

    @staticmethod
    def solve(
        sources: FloatArray,
        targets: FloatArray,
        weights: FloatArray,
        solver: NearestRotationSolver,
        degeneracy_tolerance: float,
    ) -> FloatArray:
        """
        Return the optimal rotation matrix of each problem, with shape (..., 3, 3).

        Parameters
        ----------
        sources : FloatArray
            Vectors before the rotation with shape (..., M, 3).
        targets : FloatArray
            Vectors after the rotation with shape (..., M, 3).
        weights : FloatArray
            Non-negative weights with shape (..., M).
        solver : NearestRotationSolver
            Decomposition that finds the rotation closest to ``B``.
        degeneracy_tolerance : float
            Relative size below which the second singular value of ``B`` (rank 1)
            or ``B`` itself (rank 0) counts as zero, measured against the largest
            singular value and against ``Σ w_i |s_i| |t_i|``, respectively.
        """
        profiles = VectorAligner.attitude_profiles(sources, targets, weights)
        if profiles.ndim == 2:
            return VectorAligner._solve_one(
                profiles, sources, targets, weights, solver, degeneracy_tolerance
            )
        # The rank tests are of degree 4 in B, so B is scaled to a largest entry of 1
        # first, which keeps them clear of underflow and overflow at any input scale.
        largest_entries = np.max(np.abs(profiles), axis=(-2, -1))
        divisors = np.where(largest_entries > 0.0, largest_entries, 1.0)
        scaled = profiles / divisors[..., np.newaxis, np.newaxis]
        entries = scaled.reshape(scaled.shape[:-2] + (9,))
        invariants = VectorAligner._invariants(
            [entries[..., index] for index in range(9)]
        )
        row_squares = np.stack(invariants[:3], axis=-1)
        squared_norms = invariants[0] + invariants[1] + invariants[2]
        # The cofactors are the 2×2 minors, so their norm is about σ1 σ2 against |B|² ≈ σ1².
        is_collinear = np.sqrt(invariants[3]) <= degeneracy_tolerance * squared_norms
        rotations = SpecialOrthogonalAlgebra.nearest(profiles, solver)
        if not np.any(is_collinear):
            return rotations
        scales = dot_products(weights, vector_norms(sources) * vector_norms(targets))
        is_vanishing = np.sqrt(squared_norms) <= degeneracy_tolerance * (
            scales / divisors
        )
        # For B = σ u vᵀ, the largest row is ±σ v and B v = σ u keeps the signs consistent.
        largest = np.argmax(row_squares, axis=-1)
        source_directions = np.take_along_axis(
            scaled, largest[..., np.newaxis, np.newaxis], axis=-2
        )[..., 0, :]
        target_directions = matrix_vector_products(scaled, source_directions)
        arcs = UnitQuaternionAlgebra.to_matrices(
            ShortestArc.to_wxyz(source_directions, target_directions)
        )
        arcs = np.where(is_vanishing[..., np.newaxis, np.newaxis], np.eye(3), arcs)
        return np.where(is_collinear[..., np.newaxis, np.newaxis], arcs, rotations)

    @staticmethod
    def _solve_one(
        profile: FloatArray,
        sources: FloatArray,
        targets: FloatArray,
        weights: FloatArray,
        solver: NearestRotationSolver,
        degeneracy_tolerance: float,
    ) -> FloatArray:
        """Return the optimal rotation matrix of one problem, deciding its rank with floats."""
        raw_entries: list[float] = profile.ravel().tolist()
        largest_entry = max(abs(entry) for entry in raw_entries)
        divisor = largest_entry if largest_entry > 0.0 else 1.0
        entries = [entry / divisor for entry in raw_entries]
        invariants = VectorAligner._invariants(entries)
        squared_norm = invariants[0] + invariants[1] + invariants[2]
        if math.sqrt(invariants[3]) > degeneracy_tolerance * squared_norm:
            return SpecialOrthogonalAlgebra.nearest(profile, solver)
        scale = float(
            dot_products(weights, vector_norms(sources) * vector_norms(targets))
        )
        if math.sqrt(squared_norm) <= degeneracy_tolerance * (scale / divisor):
            return np.eye(3)
        largest = max(range(3), key=invariants.__getitem__)
        scaled = np.array(entries).reshape(3, 3)
        source_direction = scaled[largest, ...]
        target_direction = scaled @ source_direction
        return UnitQuaternionAlgebra.to_matrices(
            ShortestArc.to_wxyz(source_direction, target_direction)
        )

    @staticmethod
    def _invariants[T: RingElement](entries: Sequence[T]) -> tuple[T, T, T, T]:
        """Return the squares of the three rows of ``B`` and of its cofactor matrix."""
        b00, b01, b02, b10, b11, b12, b20, b21, b22 = entries
        # Each cofactor row is the cross product of the other two rows of B.
        c0 = (b11 * b22 - b12 * b21, b12 * b20 - b10 * b22, b10 * b21 - b11 * b20)
        c1 = (b21 * b02 - b22 * b01, b22 * b00 - b20 * b02, b20 * b01 - b21 * b00)
        c2 = (b01 * b12 - b02 * b11, b02 * b10 - b00 * b12, b00 * b11 - b01 * b10)
        cofactor_square = c0[0] * c0[0]
        for component in (*c0[1:], *c1, *c2):
            cofactor_square = cofactor_square + component * component
        return (
            b00 * b00 + b01 * b01 + b02 * b02,
            b10 * b10 + b11 * b11 + b12 * b12,
            b20 * b20 + b21 * b21 + b22 * b22,
            cofactor_square,
        )
