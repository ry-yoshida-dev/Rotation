from __future__ import annotations

from abc import ABC
from typing import ClassVar, Self

import numpy as np
import numpy.typing as npt
from array_type import FloatArray

from .estimation import VectorAlignment
from .representation import RotationRepresentation
from .validation import InputValidation

DEGENERACY_TOLERANCE = 1e-10
"""Relative size below which vector alignment treats a configuration as collinear."""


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
    ) -> Self:
        """
        Estimate the rotation that best maps ``sources`` onto ``targets``.

        This solves Wahba's problem: it returns the rotation ``R`` minimizing
        ``sum(w_i * |t_i - R @ s_i|^2)``, which is never a reflection. When the
        optimum is not unique, because every pair is collinear (including a single
        pair) or the weighted correlation vanishes, it returns the optimal rotation
        of smallest angle: the smallest rotation that maps the source direction onto
        the target direction, or the identity. Use it to align point sets, after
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

        Raises
        ------
        ValueError
            If ``sources`` and ``targets`` do not have the same shape (M, 3) with
            M >= 1 or are not finite, if ``weights`` does not have shape (M,), is
            negative or non-finite, or is zero everywhere.
        """
        return cls._from_layout(cls._aligned_layout(sources, targets, weights))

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
    ) -> FloatArray:
        source_array, target_array = InputValidation.correspondences(
            sources, targets, 2
        )
        weight_array = InputValidation.weights(weights, (len(source_array),))
        matrix = VectorAlignment.solve(
            source_array, target_array, weight_array, DEGENERACY_TOLERANCE
        )
        return cls._arithmetic.from_rotation_matrices(matrix)
