import math

import numpy as np
from array_type import FloatArray

from .evaluation_path import float_list, is_single
from .nearest_rotation_solver import NearestRotationSolver
from .unit_quaternion_algebra import UnitQuaternionAlgebra
from .vector_products import cross_products, dot_products, vector_norms

_RELATIVE_TOLERANCE = 1e-5
"""Relative tolerance of the checks, kept from their original ``numpy.allclose`` form."""

_DEPENDENCE_TOLERANCE = 8.0 * float(np.finfo(np.float64).eps)
"""Sine of the angle between two columns up to which they count as linearly dependent, the rounding of Gram–Schmidt."""


class SpecialOrthogonalAlgebra:
    """
    Checks, angles, and projections of 3×3 matrices onto SO(3).

    Every method takes one matrix with shape (3, 3) or a stack with shape (..., 3, 3)
    and works on all of them at once, in float64 whatever the input's dtype and in
    closed form where one exists.
    """

    @staticmethod
    def validate(matrices: FloatArray, *, atol: float = 1e-6) -> None:
        """
        Check that every matrix is orthogonal and has determinant +1.

        A matrix passes when each entry of ``MᵀM - I`` and ``det(M) - 1`` is within
        ``atol`` plus a relative ``1e-5`` of the corresponding entry of the identity,
        as ``numpy.allclose`` measures it.

        Parameters
        ----------
        matrices : FloatArray
            Matrices with shape (..., 3, 3).
        atol : float, default 1e-6
            Absolute tolerance of the orthogonality and determinant checks.

        Raises
        ------
        ValueError
            If a matrix is not orthogonal or does not have determinant +1.
        """
        matrices = np.asarray(matrices, dtype=np.float64)
        identity = np.eye(3)
        gram = np.swapaxes(matrices, -1, -2) @ matrices
        errors: FloatArray = np.abs(gram - identity)
        if not np.all(errors - _RELATIVE_TOLERANCE * identity <= atol):
            worst = float(np.max(errors))
            raise ValueError(
                f"Invalid rotation matrix: must be orthogonal, got a deviation of {worst} from orthogonality."
            )
        determinants = SpecialOrthogonalAlgebra.determinants(matrices)
        deviations: FloatArray = np.abs(determinants - 1.0)
        if not np.all(deviations <= atol + _RELATIVE_TOLERANCE):
            raise ValueError(
                f"Invalid rotation matrix: must have determinant +1, got a deviation of {float(np.max(deviations))}."
            )

    @staticmethod
    def determinants(matrices: FloatArray) -> FloatArray:
        """
        Return the determinant of each matrix, by cofactor expansion.

        Parameters
        ----------
        matrices : FloatArray
            Matrices with shape (..., 3, 3).

        Returns
        -------
        FloatArray
            Determinants with shape (...).
        """
        m = np.asarray(matrices, dtype=np.float64)
        return np.asarray(
            m[..., 0, 0] * (m[..., 1, 1] * m[..., 2, 2] - m[..., 1, 2] * m[..., 2, 1])
            - m[..., 0, 1] * (m[..., 1, 0] * m[..., 2, 2] - m[..., 1, 2] * m[..., 2, 0])
            + m[..., 0, 2]
            * (m[..., 1, 0] * m[..., 2, 1] - m[..., 1, 1] * m[..., 2, 0]),
            dtype=np.float64,
        )

    @staticmethod
    def angles(matrices: FloatArray) -> FloatArray:
        """
        Return the rotation angle of each rotation matrix in radians, in [0, π].

        The angle is ``atan2(sin θ, cos θ)`` with ``sin θ`` from the antisymmetric part
        and ``cos θ`` from the trace, accurate to a few ulps everywhere, unlike
        ``acos((trace - 1) / 2)``, which loses half the digits near 0 and π.

        Parameters
        ----------
        matrices : FloatArray
            Rotation matrices with shape (..., 3, 3).

        Returns
        -------
        FloatArray
            Angles with shape (...).
        """
        if is_single(matrices, 2):
            m00, m01, m02, m10, m11, m12, m20, m21, m22 = float_list(matrices)
            ax, ay, az = m21 - m12, m02 - m20, m10 - m01
            sine = 0.5 * math.sqrt(ax * ax + ay * ay + az * az)
            angle = math.atan2(sine, 0.5 * (m00 + m11 + m22 - 1.0))
            return np.full(matrices.shape[:-2], angle)
        m = np.asarray(matrices, dtype=np.float64)
        x = m[..., 2, 1] - m[..., 1, 2]
        y = m[..., 0, 2] - m[..., 2, 0]
        z = m[..., 1, 0] - m[..., 0, 1]
        sines = 0.5 * np.sqrt(x * x + y * y + z * z)
        cosines = 0.5 * (m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2] - 1.0)
        return np.arctan2(sines, cosines)

    @staticmethod
    def nearest(
        matrices: FloatArray,
        solver: NearestRotationSolver = NearestRotationSolver.SVD,
    ) -> FloatArray:
        """
        Return the rotation matrix closest to each matrix in the Frobenius norm.

        Parameters
        ----------
        matrices : FloatArray
            Approximate rotation matrices with shape (..., 3, 3).
        solver : NearestRotationSolver, default NearestRotationSolver.SVD
            Decomposition that finds the closest rotation.
        """
        match solver:
            case NearestRotationSolver.SVD:
                return SpecialOrthogonalAlgebra.project_by_svd(matrices)
            case NearestRotationSolver.QUATERNION:
                return SpecialOrthogonalAlgebra.project_by_quaternion(matrices)

    @staticmethod
    def project_by_svd(matrices: FloatArray) -> FloatArray:
        """
        Return the rotation matrix closest to each matrix in the Frobenius norm.

        Parameters
        ----------
        matrices : FloatArray
            Approximate rotation matrices with shape (..., 3, 3).
        """
        decomposition = np.linalg.svd(np.asarray(matrices, dtype=np.float64))
        left: FloatArray = decomposition.U
        right: FloatArray = decomposition.Vh
        # Flip the last singular direction where needed to turn a reflection into a rotation.
        signs = np.sign(SpecialOrthogonalAlgebra.determinants(left @ right))
        left[..., :, -1] *= signs[..., np.newaxis]
        return left @ right

    @staticmethod
    def project_by_quaternion(matrices: FloatArray) -> FloatArray:
        """
        Return the rotation matrix closest to each matrix, from the dominant eigenvector of Davenport's matrix.

        The result equals ``project_by_svd`` wherever the closest rotation is unique.

        Parameters
        ----------
        matrices : FloatArray
            Approximate rotation matrices with shape (..., 3, 3).
        """
        return UnitQuaternionAlgebra.to_matrices(
            UnitQuaternionAlgebra.trace_maximizers(matrices)
        )

    @staticmethod
    def project_by_qr(matrices: FloatArray) -> FloatArray:
        """
        Return the rotation whose first two columns orthonormalize those of each matrix.

        This is the Q factor of the QR decomposition with a positive diagonal of R,
        computed in closed form by Gram–Schmidt with one reorthogonalization pass;
        the third column is the cross product of the first two, which makes the
        determinant +1. The result keeps the direction of the first column. It is
        cheaper than the SVD projection but not the closest rotation in general.
        Matrices whose first two columns are linearly dependent up to rounding, or
        have squares out of the range of floats, give non-finite results.

        Parameters
        ----------
        matrices : FloatArray
            Approximate rotation matrices with shape (..., 3, 3).
        """
        matrices = np.asarray(matrices, dtype=np.float64)
        first = matrices[..., :, 0]
        second = matrices[..., :, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            lengths = vector_norms(first, keepdims=True)
            first = first / np.where(np.isfinite(lengths), lengths, np.nan)
            limits = _DEPENDENCE_TOLERANCE * vector_norms(second, keepdims=True)
            for _ in range(2):
                overlap = dot_products(first, second)
                second = second - overlap[..., np.newaxis] * first
            norms = vector_norms(second, keepdims=True)
            # What remains of a dependent column is rounding, which has no direction.
            second = second / np.where(norms > limits, norms, np.nan)
        rotations = np.empty(matrices.shape, dtype=np.float64)
        rotations[..., :, 0] = first
        rotations[..., :, 1] = second
        rotations[..., :, 2] = cross_products(first, second)
        return rotations
