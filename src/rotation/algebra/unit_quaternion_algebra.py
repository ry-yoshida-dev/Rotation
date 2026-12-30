import math
from collections.abc import Sequence

import numpy as np
from array_type import FloatArray

from .evaluation_path import float_list, is_single
from .polynomial import BilinearMap, QuadraticMap, QuaternionPolynomials
from .vector_products import vector_norms

_SHEPPERD_ROW_LISTS: tuple[tuple[int, ...], ...] = (
    (0, 4, 5, 6),
    (4, 1, 7, 8),
    (5, 7, 2, 9),
    (6, 8, 9, 3),
)
"""Indices into the ten products ``4 q_i q_j`` that form each row ``4 q_i q`` of ``4 q qᵀ``."""

_SHEPPERD_ROWS = np.array(_SHEPPERD_ROW_LISTS)
"""The same indices as an array, for stacks."""

_PRODUCT = BilinearMap(QuaternionPolynomials.product, 4, 4)
_RELATIVE_PRODUCT = BilinearMap(QuaternionPolynomials.relative_product, 4, 4)
_SCALED_MATRIX = QuadraticMap(QuaternionPolynomials.scaled_matrix, 4)
_UNIT_MATRIX = QuadraticMap(
    lambda quaternion: QuaternionPolynomials.scaled_matrix(quaternion)[:9], 4
)


class UnitQuaternionAlgebra:
    """
    Closed-form arithmetic on unit quaternions ``[w, x, y, z]`` in scalar-first order.

    Every method takes stacks with shape (..., 4), broadcasts stacks against each
    other like NumPy, and works on all of them at once, in
    float64 whatever the input's dtype. Methods whose result does not
    depend on the scale of a quaternion, such as conversion to a matrix or the angle,
    accept quaternions that are only approximately normalized.
    """

    @staticmethod
    def multiply(left: FloatArray, right: FloatArray) -> FloatArray:
        """
        Return the Hamilton product ``left ⊗ right``, the rotation applying ``right`` first.

        Parameters
        ----------
        left : FloatArray
            Quaternions with shape (..., 4).
        right : FloatArray
            Quaternions with shape (..., 4).
        """
        if is_single(left, 1) and is_single(right, 1):
            product = QuaternionPolynomials.product(float_list(left), float_list(right))
            return UnitQuaternionAlgebra._pair_result(product, left, right)
        return _PRODUCT(
            np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
        )

    @staticmethod
    def relative(left: FloatArray, right: FloatArray) -> FloatArray:
        """
        Return ``conj(left) ⊗ right``, the rotation that takes ``left`` to ``right`` when applied after ``left``.

        For unit quaternions it equals ``multiply(conjugate(left), right)`` without
        forming the conjugate.

        Parameters
        ----------
        left : FloatArray
            Quaternions with shape (..., 4).
        right : FloatArray
            Quaternions with shape (..., 4).
        """
        if is_single(left, 1) and is_single(right, 1):
            product = QuaternionPolynomials.relative_product(
                float_list(left), float_list(right)
            )
            return UnitQuaternionAlgebra._pair_result(product, left, right)
        return _RELATIVE_PRODUCT(
            np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
        )

    @staticmethod
    def conjugate(quaternions: FloatArray) -> FloatArray:
        """
        Return ``[w, -x, -y, -z]``, the inverse rotation of a unit quaternion.

        Parameters
        ----------
        quaternions : FloatArray
            Quaternions with shape (..., 4).
        """
        quaternions = np.asarray(quaternions, dtype=np.float64)
        conjugates = -quaternions
        conjugates[..., 0] = quaternions[..., 0]
        return conjugates

    @staticmethod
    def normalize(quaternions: FloatArray) -> FloatArray:
        """
        Return each quaternion divided by its Euclidean norm.

        Parameters
        ----------
        quaternions : FloatArray
            Non-zero quaternions with shape (..., 4).
        """
        if is_single(quaternions, 1):
            unit = UnitQuaternionAlgebra._normalized_floats(float_list(quaternions))
            return np.array(unit).reshape(quaternions.shape)
        quaternions = np.asarray(quaternions, dtype=np.float64)
        return quaternions / vector_norms(quaternions, keepdims=True)

    @staticmethod
    def canonical(quaternions: FloatArray) -> FloatArray:
        """
        Return the sign of each quaternion whose scalar part is non-negative.

        When the scalar part is zero, the first non-zero component of the vector part
        is made positive, so every rotation has exactly one canonical quaternion.

        Parameters
        ----------
        quaternions : FloatArray
            Quaternions with shape (..., 4).
        """
        quaternions = np.asarray(quaternions, dtype=np.float64)
        # The first non-zero component decides the sign; w comes first.
        is_nonzero = np.abs(quaternions) > 0.0
        first = np.argmax(is_nonzero, axis=-1)[..., np.newaxis]
        leading = np.take_along_axis(quaternions, first, axis=-1)
        return np.where(leading < 0.0, -quaternions, quaternions)

    @staticmethod
    def to_matrices(
        quaternions: FloatArray, *, is_normalized: bool = False
    ) -> FloatArray:
        """
        Return the rotation matrix of each quaternion, normalizing it on the way.

        Parameters
        ----------
        quaternions : FloatArray
            Non-zero quaternions with shape (..., 4).
        is_normalized : bool, default False
            Whether the quaternions are known to be normalized up to rounding, as those
            computed from rotation vectors are, which skips the normalization.

        Returns
        -------
        FloatArray
            Rotation matrices with shape (..., 3, 3) in the column-vector convention.
        """
        shape = quaternions.shape[:-1] + (3, 3)
        if is_single(quaternions, 1):
            entries = QuaternionPolynomials.scaled_matrix(float_list(quaternions))
            if is_normalized:
                return np.array(entries[:9]).reshape(shape)
            squared_norm = entries[9]
            if squared_norm == 0.0:
                # NumPy divides 0 by 0 into NaN, where Python floats raise.
                return np.full(shape, math.nan)
            return np.array([entry / squared_norm for entry in entries[:9]]).reshape(
                shape
            )
        quaternions = np.asarray(quaternions, dtype=np.float64)
        if is_normalized:
            matrices = _UNIT_MATRIX(quaternions)
        else:
            matrices = _SCALED_MATRIX.ratios(quaternions)
        return matrices.reshape(shape)

    @staticmethod
    def from_matrices(matrices: FloatArray) -> FloatArray:
        """
        Return the unit quaternion of each rotation matrix by Shepperd's method.

        The matrix entries give every product ``4 q_i q_j`` of the quaternion's
        components linearly. The row of the largest square ``4 q_i²`` is divided by
        its own square root, so the division is always by at least 1 and the result
        is accurate to a few ulps at every angle, including near 0 and π. The chosen
        component is positive. For a matrix that is only approximately orthogonal,
        the result is normalized, which also projects it onto a rotation.

        Parameters
        ----------
        matrices : FloatArray
            Rotation matrices with shape (..., 3, 3).

        Returns
        -------
        FloatArray
            Unit quaternions with shape (..., 4).
        """
        if is_single(matrices, 2):
            scalar_products = QuaternionPolynomials.matrix_products(
                float_list(matrices)
            )
            chosen = max(range(4), key=scalar_products.__getitem__)
            row = [scalar_products[index] for index in _SHEPPERD_ROW_LISTS[chosen]]
            unit = UnitQuaternionAlgebra._normalized_floats(row)
            return np.array(unit).reshape(matrices.shape[:-2] + (4,))
        matrices = np.asarray(matrices, dtype=np.float64)
        entries = matrices.reshape(matrices.shape[:-2] + (9,))
        products = np.stack(
            QuaternionPolynomials.matrix_products(
                [entries[..., index] for index in range(9)]
            ),
            axis=-1,
        )
        largest = np.argmax(products[..., :4], axis=-1)
        rows = np.take_along_axis(products, _SHEPPERD_ROWS[largest], axis=-1)
        return UnitQuaternionAlgebra.normalize(rows)

    @staticmethod
    def angles(quaternions: FloatArray) -> FloatArray:
        """
        Return the rotation angle of each quaternion in radians, in [0, π].

        The angle is ``2 atan2(|v|, |w|)``, accurate to a few ulps everywhere,
        unlike ``2 acos(|w|)``, which loses half the digits near 0.

        Parameters
        ----------
        quaternions : FloatArray
            Quaternions with shape (..., 4), not necessarily normalized.

        Returns
        -------
        FloatArray
            Angles with shape (...).
        """
        if is_single(quaternions, 1):
            w, x, y, z = float_list(quaternions)
            angle = 2.0 * math.atan2(math.hypot(math.hypot(x, y), z), abs(w))
            return np.full(quaternions.shape[:-1], angle)
        quaternions = np.asarray(quaternions, dtype=np.float64)
        sines = np.hypot(
            np.hypot(quaternions[..., 1], quaternions[..., 2]), quaternions[..., 3]
        )
        return 2.0 * np.arctan2(sines, np.abs(quaternions[..., 0]))

    @staticmethod
    def dominant_eigenvectors(matrices: FloatArray) -> FloatArray:
        """
        Return the unit eigenvector of the largest eigenvalue of each symmetric 4×4 matrix.

        It maximizes ``qᵀ K q`` over unit quaternions ``q``, the form that chordal
        rotation means (Markley) and vector alignments (Davenport, Horn) take.

        Parameters
        ----------
        matrices : FloatArray
            Symmetric matrices ``K`` with shape (..., 4, 4).

        Returns
        -------
        FloatArray
            Unit quaternions with shape (..., 4), of either sign.
        """
        _, eigenvectors = np.linalg.eigh(np.asarray(matrices, dtype=np.float64))
        return np.asarray(eigenvectors[..., :, -1], dtype=np.float64)

    @staticmethod
    def trace_maximizers(matrices: FloatArray) -> FloatArray:
        """
        Return the unit quaternion of the rotation ``R`` maximizing ``trace(Rᵀ B)`` for each ``B``.

        This is the rotation closest to ``B`` in the Frobenius norm. It solves
        Davenport's q-method: ``trace(R(q)ᵀ B) = qᵀ K q`` for a symmetric 4×4 matrix
        ``K`` built linearly from ``B``, so the optimum is the dominant eigenvector of
        ``K``.

        Parameters
        ----------
        matrices : FloatArray
            Matrices ``B`` with shape (..., 3, 3).

        Returns
        -------
        FloatArray
            Unit quaternions with shape (..., 4), of either sign.
        """
        matrices = np.asarray(matrices, dtype=np.float64)
        b00, b01, b02 = matrices[..., 0, 0], matrices[..., 0, 1], matrices[..., 0, 2]
        b10, b11, b12 = matrices[..., 1, 0], matrices[..., 1, 1], matrices[..., 1, 2]
        b20, b21, b22 = matrices[..., 2, 0], matrices[..., 2, 1], matrices[..., 2, 2]
        davenport = np.empty((*matrices.shape[:-2], 4, 4), dtype=np.float64)
        davenport[..., 0, 0] = b00 + b11 + b22
        davenport[..., 1, 1] = b00 - b11 - b22
        davenport[..., 2, 2] = -b00 + b11 - b22
        davenport[..., 3, 3] = -b00 - b11 + b22
        davenport[..., 0, 1] = davenport[..., 1, 0] = b21 - b12
        davenport[..., 0, 2] = davenport[..., 2, 0] = b02 - b20
        davenport[..., 0, 3] = davenport[..., 3, 0] = b10 - b01
        davenport[..., 1, 2] = davenport[..., 2, 1] = b01 + b10
        davenport[..., 1, 3] = davenport[..., 3, 1] = b02 + b20
        davenport[..., 2, 3] = davenport[..., 3, 2] = b12 + b21
        return UnitQuaternionAlgebra.dominant_eigenvectors(davenport)

    @staticmethod
    def _pair_result(
        components: tuple[float, float, float, float],
        left: FloatArray,
        right: FloatArray,
    ) -> FloatArray:
        """Return the components of one product with the shape of the longer operand."""
        shape = left.shape if left.ndim >= right.ndim else right.shape
        return np.array(components).reshape(shape)

    @staticmethod
    def _normalized_floats(components: Sequence[float]) -> list[float]:
        """Return one quaternion divided by its norm, with NumPy's NaN for a zero quaternion."""
        w, x, y, z = components
        norm = math.sqrt(w * w + x * x + y * y + z * z)
        if norm == 0.0:
            return [math.nan] * 4
        return [w / norm, x / norm, y / norm, z / norm]
