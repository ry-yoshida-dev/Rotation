from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import ClassVar, Self, override

import numpy as np
import numpy.typing as npt
from array_type import FloatArray

from ..algebra import ExponentialMap, SkewSymmetricMatrix
from ..arithmetic import RotationArithmetic
from ..batch import BatchRotation
from ..readonly_array import as_readonly, to_readonly_array
from ..vector_products import vector_norms
from .arithmetic import RotationVectorArithmetic
from .single import RotationVector


@dataclass(frozen=True, eq=False)
class RotationVectors(BatchRotation[RotationVector]):
    """
    N rotations stored as rotation vectors (axis–angle).

    Each row's direction is its rotation axis and its length is its rotation angle in
    radians. Conversions from other representations return lengths in [0, π].

    Parameters
    ----------
    value : FloatArray
        Rotation vectors with shape (N, 3).

    Raises
    ------
    ValueError
        If ``value`` does not have shape (N, 3) or contains non-finite components.
    """

    value: FloatArray

    _arithmetic: ClassVar[RotationArithmetic] = RotationVectorArithmetic()

    def __post_init__(self) -> None:
        """Validate the vectors and store a read-only float64 copy of them."""
        vectors = np.asarray(self.value, dtype=np.float64)
        if vectors.ndim != 2 or vectors.shape[1] != 3:
            raise ValueError(
                f"Invalid rotation vectors: must be a shape (N, 3) array, got shape {vectors.shape}."
            )
        if not np.isfinite(vectors).all():
            raise ValueError("Invalid rotation vectors: must be finite.")
        object.__setattr__(self, "value", to_readonly_array(vectors))

    @classmethod
    def from_axes_angles(cls, axes: npt.ArrayLike, angles: npt.ArrayLike) -> Self:
        """
        Create rotation vectors from rotation axes and angles.

        Parameters
        ----------
        axes : array_like
            Rotation axes with shape (N, 3). They do not need to be normalized.
        angles : array_like
            Rotation angles in radians with shape (N,).

        Raises
        ------
        ValueError
            If ``axes`` does not have shape (N, 3), ``angles`` does not have shape
            (N,), or an axis has zero length.
        """
        axes_array = np.asarray(axes, dtype=np.float64)
        angles_array = np.asarray(angles, dtype=np.float64)
        if axes_array.ndim != 2 or axes_array.shape[1] != 3:
            raise ValueError(
                f"Invalid rotation axes: must be a shape (N, 3) array, got shape {axes_array.shape}."
            )
        if angles_array.shape != (len(axes_array),):
            raise ValueError(
                f"Invalid angles: must be a shape ({len(axes_array)},) array, got shape {angles_array.shape}."
            )
        norms = vector_norms(axes_array)
        if np.any(np.isclose(norms, 0.0)):
            raise ValueError("Invalid rotation axes: must have non-zero length.")
        return cls(value=axes_array * (angles_array / norms)[:, np.newaxis])

    @classmethod
    def from_skew_matrices(cls, matrices: npt.ArrayLike) -> Self:
        """
        Create rotation vectors from their skew-symmetric matrices, the vee map.

        Parameters
        ----------
        matrices : array_like
            Skew-symmetric matrices with shape (N, 3, 3).

        Raises
        ------
        ValueError
            If ``matrices`` does not have shape (N, 3, 3) or a matrix is not
            skew-symmetric.
        """
        array = np.asarray(matrices, dtype=np.float64)
        if array.ndim != 3 or array.shape[1:] != (3, 3):
            raise ValueError(
                f"Invalid matrices: must be a shape (N, 3, 3) array, got shape {array.shape}."
            )
        return cls(value=SkewSymmetricMatrix.to_vectors(array).reshape(-1, 3))

    @property
    def skew_matrices(self) -> FloatArray:
        """Return the skew-symmetric matrix of each vector with shape (N, 3, 3), the hat map."""
        return SkewSymmetricMatrix.from_vectors(self.value)

    @property
    def axes(self) -> FloatArray:
        """
        Return the unit rotation axes with shape (N, 3).

        Raises
        ------
        ValueError
            If a vector has zero length, so that its axis is undefined.
        """
        lengths = self.angles
        if np.any(np.isclose(lengths, 0.0)):
            raise ValueError("The axis of the identity rotation is undefined.")
        return self.value / lengths[:, np.newaxis]

    @cached_property
    def left_jacobians(self) -> FloatArray:
        """
        Return the left Jacobian ``J_l(ω)`` of the exponential map at each vector, with shape (N, 3, 3).

        See ``RotationVector.left_jacobian``.
        """
        return as_readonly(ExponentialMap.left_jacobians(self.value))

    @cached_property
    def right_jacobians(self) -> FloatArray:
        """
        Return the right Jacobian ``J_r(ω) = J_l(ω)ᵀ`` at each vector, with shape (N, 3, 3).

        See ``RotationVector.right_jacobian``.
        """
        return as_readonly(ExponentialMap.right_jacobians(self.value))

    @cached_property
    def inverse_left_jacobians(self) -> FloatArray:
        """
        Return ``J_l(ω)⁻¹`` at each vector in closed form, with shape (N, 3, 3).

        See ``RotationVector.inverse_left_jacobian``.
        """
        return as_readonly(ExponentialMap.inverse_left_jacobians(self.value))

    @cached_property
    def inverse_right_jacobians(self) -> FloatArray:
        """
        Return ``J_r(ω)⁻¹`` at each vector in closed form, with shape (N, 3, 3).

        See ``RotationVector.inverse_right_jacobian``.
        """
        return as_readonly(ExponentialMap.inverse_right_jacobians(self.value))

    @override
    def _single_with_value(self, value: FloatArray) -> RotationVector:
        return RotationVector._trusted({"value": value})
