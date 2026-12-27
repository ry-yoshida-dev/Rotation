from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Self, override

import numpy as np
import numpy.typing as npt
from array_type import FloatArray

from ..algebra import NearestRotationSolver, SpecialOrthogonalMatrix
from ..arithmetic import RotationArithmetic
from ..batch import BatchRotation
from ..readonly_array import to_readonly_array
from .arithmetic import MatrixArithmetic
from .single import RotationMatrix


@dataclass(frozen=True, eq=False)
class RotationMatrices(BatchRotation[RotationMatrix]):
    """
    N rotations stored as 3×3 matrices in SO(3).

    Matrices follow the column-vector convention ``v_new = R @ v``.

    Parameters
    ----------
    value : FloatArray
        Rotation matrices with shape (N, 3, 3).

    Raises
    ------
    ValueError
        If ``value`` does not have shape (N, 3, 3), or if a matrix is not orthogonal
        or does not have determinant +1, within the tolerance of
        ``SpecialOrthogonalMatrix.validate``.
    """

    value: FloatArray

    _arithmetic: ClassVar[RotationArithmetic] = MatrixArithmetic()

    def __post_init__(self) -> None:
        """Validate the matrices and store a read-only float64 copy of them."""
        matrices = RotationMatrices._as_matrices(self.value)
        SpecialOrthogonalMatrix.validate(matrices)
        object.__setattr__(self, "value", to_readonly_array(matrices))

    @classmethod
    def from_approximate_matrices(
        cls,
        value: npt.ArrayLike,
        solver: NearestRotationSolver = NearestRotationSolver.SVD,
    ) -> Self:
        """
        Create the rotation matrices closest to approximate ones in the Frobenius norm, such as a drifted product or a noisy estimate.

        Parameters
        ----------
        value : array_like
            Approximate rotation matrices with shape (N, 3, 3).
        solver : NearestRotationSolver, default NearestRotationSolver.SVD
            Decomposition that finds the closest rotation.

        Raises
        ------
        ValueError
            If ``value`` does not have shape (N, 3, 3) or is not finite.
        """
        matrices = cls._as_finite_approximation(value)
        return cls._from_layout(SpecialOrthogonalMatrix.nearest(matrices, solver))

    @classmethod
    def from_approximate_matrices_by_svd(cls, value: npt.ArrayLike) -> Self:
        """
        Create the rotation matrices closest to approximate ones in the Frobenius norm, by singular value decomposition.

        Parameters
        ----------
        value : array_like
            Approximate rotation matrices with shape (N, 3, 3).

        Raises
        ------
        ValueError
            If ``value`` does not have shape (N, 3, 3) or is not finite.
        """
        return cls.from_approximate_matrices(value, NearestRotationSolver.SVD)

    @classmethod
    def from_approximate_matrices_by_qr(cls, value: npt.ArrayLike) -> Self:
        """
        Create rotation matrices from approximate ones by Gram–Schmidt orthonormalization of the columns, the QR decomposition.

        Each result keeps the direction of its first column. It is cheaper than
        ``from_approximate_matrices_by_svd`` but not the closest rotation in general.
        Gram–Schmidt is undefined when the first two columns are linearly dependent,
        so such input is rejected rather than turned into an arbitrary rotation.

        Parameters
        ----------
        value : array_like
            Approximate rotation matrices with shape (N, 3, 3).

        Raises
        ------
        ValueError
            If ``value`` does not have shape (N, 3, 3) or is not finite, or if the
            first two columns of a matrix are linearly dependent.
        """
        matrices = cls._as_finite_approximation(value)
        projected = SpecialOrthogonalMatrix.project_by_qr(matrices)
        if not np.isfinite(projected).all():
            raise ValueError(
                "Invalid approximate matrices: the first two columns must be linearly independent."
            )
        return cls._from_layout(projected)

    @property
    def x_axes(self) -> FloatArray:
        """Return the first columns, the rotated x-axes, with shape (N, 3)."""
        return self.value[:, :, 0]

    @property
    def y_axes(self) -> FloatArray:
        """Return the second columns, the rotated y-axes, with shape (N, 3)."""
        return self.value[:, :, 1]

    @property
    def z_axes(self) -> FloatArray:
        """Return the third columns, the rotated z-axes, with shape (N, 3)."""
        return self.value[:, :, 2]

    @override
    def _single_with_value(self, value: FloatArray) -> RotationMatrix:
        return RotationMatrix._trusted({"value": value})

    @staticmethod
    def _as_matrices(value: npt.ArrayLike) -> FloatArray:
        matrices = np.asarray(value, dtype=np.float64)
        if matrices.ndim != 3 or matrices.shape[1:] != (3, 3):
            raise ValueError(
                f"Invalid rotation matrices: must be a shape (N, 3, 3) array, got shape {matrices.shape}."
            )
        return matrices

    @staticmethod
    def _as_finite_approximation(value: npt.ArrayLike) -> FloatArray:
        matrices = RotationMatrices._as_matrices(value)
        if not np.isfinite(matrices).all():
            raise ValueError("Invalid approximate matrices: must be finite.")
        return matrices
