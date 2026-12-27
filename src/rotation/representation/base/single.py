from __future__ import annotations

from abc import ABC
from typing import ClassVar, Self

import numpy as np
import numpy.typing as npt
from array_type import FloatArray

from ...algebra import NearestRotationSolver, ShortestArc
from ...estimation import VectorAlignment
from .representation import RotationRepresentation
from .validation import InputValidation

DEGENERACY_TOLERANCE = 1e-10
"""Default relative size below which vector alignment treats a configuration as collinear."""


class SingleRotation(RotationRepresentation, ABC):
    """
    One rotation, in any representation.

    Representations convert into each other with ``from_rotation``, and compose with
    ``@`` regardless of the representation of the right operand.
    """

    _is_batch: ClassVar[bool] = False

    @classmethod
    def from_rotation(cls, rotation: SingleRotation) -> Self:
        """
        Convert a rotation from any representation into this one.

        Parameters
        ----------
        rotation : SingleRotation
            Rotation to convert.
        """
        return cls._from_layout(cls._converted_layout(rotation))

    @classmethod
    def identity(cls) -> Self:
        """Create the identity rotation, which leaves every vector unchanged."""
        return cls._from_layout(cls._identity_layout())

    @classmethod
    def random(cls, generator: np.random.Generator) -> Self:
        """
        Draw a rotation uniformly at random from SO(3).

        Parameters
        ----------
        generator : numpy.random.Generator
            Source of randomness, such as ``np.random.default_rng(seed)``.
        """
        return cls._from_layout(cls._random_layout(generator))

    @classmethod
    def align_vectors(
        cls,
        sources: npt.ArrayLike,
        targets: npt.ArrayLike,
        weights: npt.ArrayLike | None = None,
        *,
        solver: NearestRotationSolver = NearestRotationSolver.SVD,
        degeneracy_tolerance: float = DEGENERACY_TOLERANCE,
    ) -> Self:
        """
        Estimate the rotation that best maps ``sources`` onto ``targets``.

        This solves Wahba's problem: it returns the rotation ``R`` minimizing
        ``sum(w_i * |t_i - R @ s_i|^2)``, which is never a reflection. When the
        optimum is not unique, because every pair is collinear (including a single
        pair) or the weighted correlation vanishes, it returns the optimal rotation
        of smallest angle: the smallest rotation that maps the source direction onto
        the target direction, or the identity. When the best orthogonal fit is a
        reflection with equal smallest singular values, such as targets opposite to
        sources in every direction, several rotations are equally good and one of
        them is returned. Use it to align point sets, after
        subtracting each set's (weighted) centroid.

        Parameters
        ----------
        sources : array_like
            Vectors before the rotation, with shape (M, 3).
        targets : array_like
            Corresponding vectors after the rotation, with shape (M, 3).
        weights : array_like or None, default None
            Non-negative weight of each pair with shape (M,). ``None`` weighs every
            pair equally.
        solver : NearestRotationSolver, default NearestRotationSolver.SVD
            Decomposition that finds the optimal rotation: SVD is the Kabsch–Umeyama
            method and QUATERNION is Horn's.
        degeneracy_tolerance : float, default 1e-10
            Ratio of the second to the largest singular value of the attitude
            profile matrix below which the pairs count as collinear; finite and
            non-negative.

        Raises
        ------
        ValueError
            If ``sources`` and ``targets`` do not have the same shape (M, 3) with
            M >= 1 or are not finite, if ``weights`` does not have shape (M,), is
            negative or non-finite, or is zero everywhere, or if
            ``degeneracy_tolerance`` is negative or not finite.
        """
        return cls._from_layout(
            cls._aligned_layout(sources, targets, weights, solver, degeneracy_tolerance)
        )

    @classmethod
    def between_vectors(cls, source: npt.ArrayLike, target: npt.ArrayLike) -> Self:
        """
        Create the smallest rotation that turns the direction of ``source`` into that of ``target``.

        The rotation is about ``source × target``. For opposite directions, where
        every perpendicular axis gives a half turn, the axis is perpendicular to
        ``source`` and to the coordinate axis along which ``source`` has its
        smallest component.

        Parameters
        ----------
        source : array_like
            Direction before the rotation with shape (3,), of any non-zero length.
        target : array_like
            Direction after the rotation with shape (3,), of any non-zero length.

        Raises
        ------
        ValueError
            If ``source`` or ``target`` does not have shape (3,), is not finite, or
            has zero length.
        """
        return cls._from_layout(cls._arc_layout(source, target))

    @property
    def angle(self) -> float:
        """
        Return the rotation angle in radians, in [0, π].

        ``RotationVector`` returns its stored length instead, which may exceed π.
        """
        return float(self._angles)

    def angle_to(self, other: SingleRotation) -> float:
        """
        Return the angle in radians, in [0, π], of the rotation from ``self`` to ``other``.

        This is the geodesic distance between the two rotations.

        Parameters
        ----------
        other : SingleRotation
            Rotation to measure the distance to.
        """
        return float(self._relative_angles(other))

    def is_close(self, other: SingleRotation, *, atol: float = 1e-6) -> bool:
        """
        Return whether ``other`` is the same rotation within an angle of ``atol`` radians.

        Representations that store the same rotation differently, such as the
        quaternions q and -q, are close.

        Parameters
        ----------
        other : SingleRotation
            Rotation to compare with.
        atol : float, default 1e-6
            Largest angle in radians between the rotations that counts as close.
        """
        return self.angle_to(other) <= atol

    def slerp(self, other: SingleRotation, fraction: float) -> Self:
        """
        Return the rotation ``fraction`` of the way along the shortest geodesic from ``self`` to ``other``.

        This is spherical linear interpolation, ``self ∘ (self⁻¹ ∘ other) ** fraction``:
        0 gives ``self``, 1 gives ``other``, and values outside [0, 1] extrapolate
        along the same geodesic at constant angular speed.

        Parameters
        ----------
        other : SingleRotation
            Rotation at ``fraction = 1``, in any representation.
        fraction : float
            Position along the geodesic.

        Raises
        ------
        TypeError
            If ``other`` is a batch; use ``BatchRotation.slerp`` to interpolate
            towards each rotation of a batch.
        ValueError
            If ``fraction`` is infinite or NaN.
        """
        if other._is_batch:
            raise TypeError(
                "Invalid other: must be a single rotation; interpolate from a batch with BatchRotation.slerp."
            )
        value = InputValidation.finite_scalar(fraction, "fraction")
        return self._with_layout(self._interpolated_layout(other, value))

    def __matmul__(self, other: SingleRotation) -> Self:
        """
        Return the composition that applies ``other`` first and then ``self``.

        The result has the representation of ``self``.
        """
        if other._is_batch:
            # Let a batch on the right broadcast this rotation through its __rmatmul__.
            return NotImplemented
        return self._with_layout(self._composed_layout(self, other))

    @classmethod
    def _identity_layout(cls) -> FloatArray:
        return cls._arithmetic.from_wxyz(np.array([1.0, 0.0, 0.0, 0.0]))

    @classmethod
    def _random_layout(cls, generator: np.random.Generator) -> FloatArray:
        return cls._arithmetic.from_wxyz(cls._random_wxyz(generator, ()))

    @classmethod
    def _aligned_layout(
        cls,
        sources: npt.ArrayLike,
        targets: npt.ArrayLike,
        weights: npt.ArrayLike | None,
        solver: NearestRotationSolver,
        degeneracy_tolerance: float,
    ) -> FloatArray:
        source_array, target_array = InputValidation.correspondences(
            sources, targets, 2
        )
        weight_array = InputValidation.weights(weights, (len(source_array),))
        tolerance = InputValidation.tolerance(
            degeneracy_tolerance, "degeneracy_tolerance"
        )
        matrix = VectorAlignment.solve(
            source_array, target_array, weight_array, solver, tolerance
        )
        return cls._arithmetic.from_rotation_matrices(matrix)

    @classmethod
    def _arc_layout(cls, source: npt.ArrayLike, target: npt.ArrayLike) -> FloatArray:
        source_array, target_array = InputValidation.directions(source, target, 1)
        quaternion = ShortestArc.to_wxyz(source_array, target_array)
        return cls._arithmetic.from_wxyz(quaternion)
