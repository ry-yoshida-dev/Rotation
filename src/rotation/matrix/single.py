from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Self

import numpy as np
import numpy.typing as npt
from array_type import FloatArray

from ..algebra import NearestRotationSolver, SpecialOrthogonalMatrix
from ..arithmetic import RotationArithmetic
from ..readonly_array import to_readonly_array
from ..single import SingleRotation
from .arithmetic import MatrixArithmetic


@dataclass(frozen=True, eq=False)
class RotationMatrix(SingleRotation):
    """
    Rotation stored as a 3×3 matrix in SO(3).

    Matrices follow the column-vector convention ``v_new = R @ v``, so each column is
    the image of the corresponding basis vector.

    Parameters
    ----------
    value : FloatArray
        Rotation matrix with shape (3, 3).

    Raises
    ------
    ValueError
        If ``value`` does not have shape (3, 3), is not orthogonal, or does not have
        determinant +1, within the tolerance of ``SpecialOrthogonalMatrix.validate``.
    """

    value: FloatArray

    _arithmetic: ClassVar[RotationArithmetic] = MatrixArithmetic()

    def __post_init__(self) -> None:
        """Validate the matrix and store a read-only float64 copy of it."""
        matrix = RotationMatrix._as_square_matrix(self.value)
        SpecialOrthogonalMatrix.validate(matrix)
        object.__setattr__(self, "value", to_readonly_array(matrix))

    @classmethod
    def unit_matrix(cls) -> Self:
        """Create the identity rotation matrix."""
        return cls.identity()

    @staticmethod
    def validate_rotation_matrix_array(
        value: npt.ArrayLike,
        *,
        atol: float = 1e-6,
    ) -> None:
        """
        Check that ``value`` is a proper rotation matrix in SO(3).

        Parameters
        ----------
        value : array_like
            Matrix to check.
        atol : float, default 1e-6
            Absolute tolerance of the orthogonality and determinant checks.

        Raises
        ------
        ValueError
            If ``value`` does not have shape (3, 3), is not orthogonal, or does not
            have determinant +1.
        """
        SpecialOrthogonalMatrix.validate(
            RotationMatrix._as_square_matrix(value), atol=atol
        )

    @classmethod
    def from_approximate_matrix(
        cls,
        value: npt.ArrayLike,
        solver: NearestRotationSolver = NearestRotationSolver.SVD,
    ) -> Self:
        """
        Create the rotation matrix closest to an approximate one in the Frobenius norm, such as a drifted product or a noisy estimate.

        Parameters
        ----------
        value : array_like
            Approximate rotation matrix with shape (3, 3).
        solver : NearestRotationSolver, default NearestRotationSolver.SVD
            Decomposition that finds the closest rotation.

        Raises
        ------
        ValueError
            If ``value`` does not have shape (3, 3) or is not finite.
        """
        matrix = cls._as_finite_approximation(value)
        return cls._from_layout(SpecialOrthogonalMatrix.nearest(matrix, solver))

    @classmethod
    def from_approximate_matrix_by_svd(cls, value: npt.ArrayLike) -> Self:
        """
        Create the rotation matrix closest to an approximate one in the Frobenius norm, by singular value decomposition.

        Parameters
        ----------
        value : array_like
            Approximate rotation matrix with shape (3, 3).

        Raises
        ------
        ValueError
            If ``value`` does not have shape (3, 3) or is not finite.
        """
        return cls.from_approximate_matrix(value, NearestRotationSolver.SVD)

    @classmethod
    def from_approximate_matrix_by_qr(cls, value: npt.ArrayLike) -> Self:
        """
        Create rotation matrix from an approximate one by Gram–Schmidt orthonormalization of the columns, the QR decomposition.

        The result keeps the direction of the first column. It is cheaper than
        ``from_approximate_matrix_by_svd`` but not the closest rotation in general.
        Gram–Schmidt is undefined when the first two columns are linearly dependent,
        so such input is rejected rather than turned into an arbitrary rotation.

        Parameters
        ----------
        value : array_like
            Approximate rotation matrix with shape (3, 3).

        Raises
        ------
        ValueError
            If ``value`` does not have shape (3, 3) or is not finite, or if the
            first two columns of the matrix are linearly dependent.
        """
        matrix = cls._as_finite_approximation(value)
        projected = SpecialOrthogonalMatrix.project_by_qr(matrix)
        if not np.isfinite(projected).all():
            raise ValueError(
                "Invalid approximate matrix: the first two columns must be linearly independent."
            )
        return cls._from_layout(projected)

    @property
    def is_orthogonal(self) -> bool:
        """Return whether the matrix is orthogonal within an absolute tolerance of 1e-6."""
        return bool(np.allclose(self.value.T @ self.value, np.eye(3), atol=1e-6))

    @property
    def is_determinant_correct(self) -> bool:
        """Return whether the determinant is +1 within an absolute tolerance of 1e-6."""
        determinants = SpecialOrthogonalMatrix.determinants(self.value)
        return bool(np.isclose(determinants, 1.0, atol=1e-6))

    @property
    def T(self) -> FloatArray:
        """Return the transpose of the matrix, which is the matrix of the inverse."""
        return self.value.T

    @property
    def x_axis(self) -> FloatArray:
        """Return the first column, the rotated x-axis, with shape (3,)."""
        return self.value[:, 0]

    @property
    def y_axis(self) -> FloatArray:
        """Return the second column, the rotated y-axis, with shape (3,)."""
        return self.value[:, 1]

    @property
    def z_axis(self) -> FloatArray:
        """Return the third column, the rotated z-axis, with shape (3,)."""
        return self.value[:, 2]

    @staticmethod
    def _as_square_matrix(value: npt.ArrayLike) -> FloatArray:
        matrix = np.asarray(value, dtype=np.float64)
        if matrix.shape != (3, 3):
            raise ValueError(
                f"Invalid rotation matrix: must be a shape (3, 3) array, got shape {matrix.shape}."
            )
        return matrix

    @staticmethod
    def _as_finite_approximation(value: npt.ArrayLike) -> FloatArray:
        matrix = RotationMatrix._as_square_matrix(value)
        if not np.isfinite(matrix).all():
            raise ValueError("Invalid approximate matrix: must be finite.")
        return matrix
