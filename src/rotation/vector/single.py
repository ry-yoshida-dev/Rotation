from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import ClassVar, Self

import numpy as np
import numpy.typing as npt
from array_type import FloatArray

from ..algebra import ExponentialMap, SkewSymmetricMatrix
from ..arithmetic import RotationArithmetic
from ..matrix import RotationMatrix
from ..readonly_array import as_readonly, to_readonly_array
from ..single import SingleRotation
from ..validation import InputValidation
from ..vector_products import unit_vectors
from .arithmetic import RotationVectorArithmetic


@dataclass(frozen=True, eq=False)
class RotationVector(SingleRotation):
    """
    Rotation stored as a rotation vector (axis–angle).

    The direction of the vector is the rotation axis, and its length is the rotation
    angle in radians, counter-clockwise when the axis points toward the viewer. Any
    length is accepted; conversions from other representations return the vector
    whose length lies in [0, π].

    Parameters
    ----------
    value : FloatArray
        Rotation vector with shape (3,).

    Raises
    ------
    ValueError
        If ``value`` does not have shape (3,) or contains non-finite components.
    """

    value: FloatArray

    _arithmetic: ClassVar[RotationArithmetic] = RotationVectorArithmetic()

    def __post_init__(self) -> None:
        """Validate the vector and store a read-only float64 copy of it."""
        vector = np.asarray(self.value, dtype=np.float64)
        if vector.shape != (3,):
            raise ValueError(
                f"Invalid rotation vector: must be a shape (3,) array, got shape {vector.shape}."
            )
        if not np.isfinite(vector).all():
            raise ValueError("Invalid rotation vector: must be finite.")
        object.__setattr__(self, "value", to_readonly_array(vector))

    @classmethod
    def from_matrix(cls, rotation_matrix: npt.ArrayLike) -> Self:
        """
        Create a rotation vector from a rotation matrix.

        Parameters
        ----------
        rotation_matrix : array_like
            Rotation matrix with shape (3, 3) in SO(3).

        Returns
        -------
        RotationVector
            Rotation vector whose angle lies in [0, π].

        Raises
        ------
        ValueError
            If ``rotation_matrix`` is not a proper rotation matrix with shape (3, 3).
        """
        return cls.from_rotation(RotationMatrix(value=np.asarray(rotation_matrix)))

    @classmethod
    def zero_vector(cls) -> Self:
        """Create the identity rotation, the zero vector."""
        return cls.identity()

    @classmethod
    def from_axis_angle(cls, axis: npt.ArrayLike, angle: float) -> Self:
        """
        Create a rotation vector from a rotation axis and an angle.

        Parameters
        ----------
        axis : array_like
            Rotation axis with shape (3,), of any non-zero length.
        angle : float
            Rotation angle in radians.

        Raises
        ------
        ValueError
            If ``axis`` does not have shape (3,), is not finite, or has zero length,
            or if ``angle`` is not finite.
        """
        axis_array = np.asarray(axis, dtype=np.float64)
        if axis_array.shape != (3,):
            raise ValueError(
                f"Invalid rotation axis: must be a shape (3,) array, got shape {axis_array.shape}."
            )
        InputValidation.require_directions(axis_array, "rotation axis")
        return cls(value=unit_vectors(axis_array) * angle)

    @classmethod
    def from_skew_matrix(cls, matrix: npt.ArrayLike) -> Self:
        """
        Create a rotation vector from its skew-symmetric matrix, the vee map.

        Parameters
        ----------
        matrix : array_like
            Skew-symmetric matrix ``[ω]×`` with shape (3, 3).

        Raises
        ------
        ValueError
            If ``matrix`` does not have shape (3, 3) or is not skew-symmetric.
        """
        array = np.asarray(matrix, dtype=np.float64)
        if array.shape != (3, 3):
            raise ValueError(
                f"Invalid matrix: must be a shape (3, 3) array, got shape {array.shape}."
            )
        return cls(value=SkewSymmetricMatrix.to_vectors(array))

    @property
    def skew_matrix(self) -> FloatArray:
        """
        Return the skew-symmetric matrix ``[ω]×`` with shape (3, 3), the hat map.

        It is the Lie algebra element of the rotation, and ``[ω]× @ v = ω × v``.
        """
        return SkewSymmetricMatrix.from_vectors(self.value)

    @property
    def axis(self) -> FloatArray:
        """
        Return the unit rotation axis with shape (3,).

        Raises
        ------
        ValueError
            If the vector has zero length, so that the axis is undefined.
        """
        if not np.any(self.value):
            raise ValueError("The axis of the identity rotation is undefined.")
        return unit_vectors(self.value)

    @cached_property
    def left_jacobian(self) -> FloatArray:
        """
        Return the left Jacobian ``J_l(ω)`` of the exponential map at this vector, with shape (3, 3).

        A small change ``δ`` of the vector changes the rotation by
        ``exp(ω + δ) ≈ exp(J_l(ω) δ) exp(ω)``.
        """
        return as_readonly(ExponentialMap.left_jacobians(self.value))

    @cached_property
    def right_jacobian(self) -> FloatArray:
        """
        Return the right Jacobian ``J_r(ω) = J_l(ω)ᵀ`` of the exponential map, with shape (3, 3).

        A small change ``δ`` of the vector changes the rotation by
        ``exp(ω + δ) ≈ exp(ω) exp(J_r(ω) δ)``.
        """
        return as_readonly(ExponentialMap.right_jacobians(self.value))

    @cached_property
    def inverse_left_jacobian(self) -> FloatArray:
        """
        Return ``J_l(ω)⁻¹`` in closed form, with shape (3, 3).

        It maps a small left perturbation ``exp(δ) R`` to the change of the rotation
        vector, ``log(exp(δ) exp(ω)) ≈ ω + J_l(ω)⁻¹ δ``. It is not finite at nonzero
        multiples of 2π.
        """
        return as_readonly(ExponentialMap.inverse_left_jacobians(self.value))

    @cached_property
    def inverse_right_jacobian(self) -> FloatArray:
        """
        Return ``J_r(ω)⁻¹`` in closed form, with shape (3, 3).

        It maps a small right perturbation ``R exp(δ)`` to the change of the rotation
        vector, ``log(exp(ω) exp(δ)) ≈ ω + J_r(ω)⁻¹ δ``. It is not finite at nonzero
        multiples of 2π.
        """
        return as_readonly(ExponentialMap.inverse_right_jacobians(self.value))
