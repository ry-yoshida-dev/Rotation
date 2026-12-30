import math

import numpy as np
from array_type import FloatArray

from .evaluation_path import SMALLEST_LENGTH, float_list, is_single
from .polynomial import QUADRATIC_TENSOR_ROWS
from .rodrigues_coefficients import RodriguesCoefficients
from .unit_quaternion_algebra import UnitQuaternionAlgebra

_REDUCTION_THRESHOLD = np.pi * (1.0 + 8.0 * np.finfo(np.float64).eps)
"""Length above which a rotation vector is wrapped, π plus the rounding of its norm."""


class ExponentialMap:
    """
    The exponential map of SO(3), its logarithm, and the Jacobians of the exponential.

    A rotation vector ``ω`` with angle ``θ = |ω|`` maps to the rotation by ``θ`` about
    ``ω / θ``. Every method takes stacks with shape (..., 3), (..., 4), or (..., 3, 3)
    and works on all of them at once, in float64 whatever the input's dtype. All
    formulas are closed form and accurate to a few ulps at every angle, including 0
    and π; see ``RodriguesCoefficients`` for how the angle-dependent coefficients
    avoid cancellation.

    The Jacobians follow the convention ``exp(ω + δ) ≈ exp(J_l(ω) δ) exp(ω)`` for the
    left Jacobian and ``exp(ω + δ) ≈ exp(ω) exp(J_r(ω) δ)`` for the right Jacobian.
    """

    @staticmethod
    def angles(vectors: FloatArray) -> FloatArray:
        """
        Return the length of each rotation vector, its rotation angle in radians.

        Parameters
        ----------
        vectors : FloatArray
            Rotation vectors with shape (..., 3).

        Returns
        -------
        FloatArray
            Angles with shape (...).
        """
        if is_single(vectors, 1):
            x, y, z = float_list(vectors)
            return np.full(vectors.shape[:-1], math.hypot(math.hypot(x, y), z))
        vectors = np.asarray(vectors, dtype=np.float64)
        return np.hypot(np.hypot(vectors[..., 0], vectors[..., 1]), vectors[..., 2])

    @staticmethod
    def to_matrices(vectors: FloatArray) -> FloatArray:
        """
        Return the rotation matrix ``exp([ω]×)`` of each rotation vector, Rodrigues' formula.

        It equals ``cos θ I + (sin θ / θ) [ω]× + ((1 - cos θ) / θ²) ω ωᵀ`` and is
        evaluated through the unit quaternion of ``ω``, whose half-angle form has no
        cancellation and needs one sine and one cosine.

        Parameters
        ----------
        vectors : FloatArray
            Rotation vectors with shape (..., 3), of any length.

        Returns
        -------
        FloatArray
            Rotation matrices with shape (..., 3, 3).
        """
        # Short stacks, and one vector, take the row-major quaternions of to_wxyz.
        if vectors.size <= 3 * QUADRATIC_TENSOR_ROWS:
            quaternions = ExponentialMap.to_wxyz(vectors)
        else:
            # Component-major quaternions feed the long-stack matrix products without
            # a transpose; only the public quaternions need to be row-major.
            rows = np.asarray(vectors, dtype=np.float64).reshape(-1, 3)
            components = np.empty((4, len(rows)), dtype=np.float64)
            ExponentialMap._write_wxyz(rows, components.T)
            quaternions = components.T.reshape(vectors.shape[:-1] + (4,))
        return UnitQuaternionAlgebra.to_matrices(quaternions, is_normalized=True)

    @staticmethod
    def to_wxyz(vectors: FloatArray) -> FloatArray:
        """
        Return the unit quaternion ``[cos(θ/2), sin(θ/2) ω/θ]`` of each rotation vector.

        Parameters
        ----------
        vectors : FloatArray
            Rotation vectors with shape (..., 3), of any length.

        Returns
        -------
        FloatArray
            Unit quaternions with shape (..., 4); the scalar part is negative for
            angles beyond π.
        """
        # Lengths are hypotenuses, which never underflow to zero for a non-zero vector,
        # so a zero length means a zero vector and any finite ratio then gives 0.
        if is_single(vectors, 1):
            x, y, z = float_list(vectors)
            angle = math.hypot(math.hypot(x, y), z)
            if not math.isfinite(angle):
                # NumPy's sine and cosine of a non-finite angle are NaN.
                return np.full(vectors.shape[:-1] + (4,), math.nan)
            ratio = math.sin(0.5 * angle) / max(angle, SMALLEST_LENGTH)
            quaternion = (math.cos(0.5 * angle), ratio * x, ratio * y, ratio * z)
            return np.array(quaternion).reshape(vectors.shape[:-1] + (4,))
        vectors = np.asarray(vectors, dtype=np.float64)
        is_rows = vectors.ndim == 2
        rows = vectors if is_rows else vectors.reshape(-1, 3)
        quaternions = np.empty((len(rows), 4), dtype=np.float64)
        ExponentialMap._write_wxyz(rows, quaternions)
        if is_rows:
            return quaternions
        return quaternions.reshape(vectors.shape[:-1] + (4,))

    @staticmethod
    def _write_wxyz(rows: FloatArray, quaternions: FloatArray) -> None:
        """Write the unit quaternions of rotation vectors (N, 3) into ``quaternions`` (N, 4), in any memory order."""
        angles = np.hypot(np.hypot(rows[:, 0], rows[:, 1]), rows[:, 2])
        halves = 0.5 * angles
        ratios = np.sin(halves)
        ratios /= np.maximum(angles, SMALLEST_LENGTH)
        _ = np.cos(halves, out=quaternions[:, 0])
        # One pass per component beats a broadcast over rows of three.
        for index in range(3):
            _ = np.multiply(rows[:, index], ratios, out=quaternions[:, index + 1])

    @staticmethod
    def from_wxyz(quaternions: FloatArray) -> FloatArray:
        """
        Return the rotation vector of each quaternion, the logarithm, with length in [0, π].

        The angle is ``2 atan2(|v|, |w|)`` and the vector is ``v`` scaled by
        ``angle / |v|``, which needs no series: both factors are accurate to a few
        ulps at every angle. ``|v|`` is a hypotenuse, which is zero only for
        ``v = 0``, where the result is the zero vector.

        Parameters
        ----------
        quaternions : FloatArray
            Quaternions with shape (..., 4), not necessarily normalized.

        Returns
        -------
        FloatArray
            Rotation vectors with shape (..., 3).
        """
        # q and -q are the same rotation; the sign of w picks the angle in [0, π].
        if is_single(quaternions, 1):
            w, x, y, z = float_list(quaternions)
            sine = math.hypot(math.hypot(x, y), z)
            scale = 2.0 * math.atan2(sine, abs(w)) / max(sine, SMALLEST_LENGTH)
            if w < 0.0:
                scale = -scale
            vector = (scale * x, scale * y, scale * z)
            return np.array(vector).reshape(quaternions.shape[:-1] + (3,))
        quaternions = np.asarray(quaternions, dtype=np.float64)
        vector_parts = quaternions[..., 1:]
        scalars = quaternions[..., 0]
        sines = np.hypot(
            np.hypot(vector_parts[..., 0], vector_parts[..., 1]), vector_parts[..., 2]
        )
        scales = 2.0 * np.arctan2(sines, np.abs(scalars))
        scales /= np.maximum(sines, SMALLEST_LENGTH)
        scales = np.where(scalars < 0.0, -scales, scales)
        return scales[..., np.newaxis] * vector_parts

    @staticmethod
    def from_matrices(matrices: FloatArray) -> FloatArray:
        """
        Return the rotation vector of each rotation matrix, the logarithm, with length in [0, π].

        The matrix goes through its quaternion by Shepperd's method, which keeps full
        precision near π, where formulas based on the trace or the antisymmetric part
        alone lose the axis.

        Parameters
        ----------
        matrices : FloatArray
            Rotation matrices with shape (..., 3, 3).

        Returns
        -------
        FloatArray
            Rotation vectors with shape (..., 3).
        """
        return ExponentialMap.from_wxyz(UnitQuaternionAlgebra.from_matrices(matrices))

    @staticmethod
    def reduce(vectors: FloatArray) -> FloatArray:
        """
        Return the rotation vector of each rotation whose length lies in [0, π].

        Vectors already in range are returned bit for bit; longer ones are wrapped by
        a multiple of 2π, which flips the direction when the wrapped angle is negative.
        Lengths within a few ulps above π count as in range, so that a rotation by
        almost exactly π keeps its direction instead of flipping on a rounding error.

        Parameters
        ----------
        vectors : FloatArray
            Rotation vectors with shape (..., 3), of any length.
        """
        if is_single(vectors, 1):
            x, y, z = float_list(vectors)
            angle = math.hypot(math.hypot(x, y), z)
            if not angle > _REDUCTION_THRESHOLD:
                return vectors
            wrapped_angle = angle % (2.0 * math.pi)
            if wrapped_angle > math.pi:
                wrapped_angle -= 2.0 * math.pi
            return vectors * (wrapped_angle / angle)
        vectors = np.asarray(vectors, dtype=np.float64)
        angles = ExponentialMap.angles(vectors)
        is_long = angles > _REDUCTION_THRESHOLD
        if not np.any(is_long):
            return vectors
        wrapped = np.remainder(angles, 2.0 * np.pi)
        wrapped = np.where(wrapped > np.pi, wrapped - 2.0 * np.pi, wrapped)
        scales = np.where(is_long, wrapped / np.where(is_long, angles, 1.0), 1.0)
        return np.where(
            is_long[..., np.newaxis], scales[..., np.newaxis] * vectors, vectors
        )

    @staticmethod
    def left_jacobians(vectors: FloatArray) -> FloatArray:
        """
        Return the left Jacobian ``J_l(ω)`` of the exponential map at each rotation vector.

        ``J_l(ω) = (sin θ / θ) I + ((1 - cos θ) / θ²) [ω]× + ((θ - sin θ) / θ³) ω ωᵀ``.
        It also maps a rotation vector to the translation part of the SE(3) exponential.

        Parameters
        ----------
        vectors : FloatArray
            Rotation vectors with shape (..., 3).

        Returns
        -------
        FloatArray
            Jacobians with shape (..., 3, 3).
        """
        vectors = np.asarray(vectors, dtype=np.float64)
        angles = ExponentialMap.angles(vectors)
        return ExponentialMap._combine(
            vectors,
            RodriguesCoefficients.sine_ratio(angles),
            RodriguesCoefficients.cosine_ratio(angles),
            RodriguesCoefficients.sine_remainder_ratio(angles),
        )

    @staticmethod
    def right_jacobians(vectors: FloatArray) -> FloatArray:
        """
        Return the right Jacobian ``J_r(ω) = J_l(-ω) = J_l(ω)ᵀ`` at each rotation vector.

        Parameters
        ----------
        vectors : FloatArray
            Rotation vectors with shape (..., 3).

        Returns
        -------
        FloatArray
            Jacobians with shape (..., 3, 3).
        """
        return ExponentialMap.left_jacobians(-np.asarray(vectors, dtype=np.float64))

    @staticmethod
    def inverse_left_jacobians(vectors: FloatArray) -> FloatArray:
        """
        Return the inverse of the left Jacobian at each rotation vector, in closed form.

        ``J_l(ω)⁻¹ = (1 - θ² c) I - (1/2) [ω]× + c ω ωᵀ`` with
        ``c = (1 - (θ/2) cot(θ/2)) / θ²``. It is singular at nonzero multiples of 2π,
        where the result is not finite.

        Parameters
        ----------
        vectors : FloatArray
            Rotation vectors with shape (..., 3).

        Returns
        -------
        FloatArray
            Inverse Jacobians with shape (..., 3, 3).
        """
        vectors = np.asarray(vectors, dtype=np.float64)
        angles = ExponentialMap.angles(vectors)
        outer = RodriguesCoefficients.cotangent_ratio(angles)
        return ExponentialMap._combine(
            vectors, 1.0 - angles * angles * outer, np.full_like(angles, -0.5), outer
        )

    @staticmethod
    def inverse_right_jacobians(vectors: FloatArray) -> FloatArray:
        """
        Return the inverse of the right Jacobian, ``J_r(ω)⁻¹ = J_l(-ω)⁻¹``, at each rotation vector.

        Parameters
        ----------
        vectors : FloatArray
            Rotation vectors with shape (..., 3).

        Returns
        -------
        FloatArray
            Inverse Jacobians with shape (..., 3, 3).
        """
        return ExponentialMap.inverse_left_jacobians(
            -np.asarray(vectors, dtype=np.float64)
        )

    @staticmethod
    def _combine(
        vectors: FloatArray,
        identity_scales: FloatArray,
        skew_scales: FloatArray,
        outer_scales: FloatArray,
    ) -> FloatArray:
        """Return ``a I + b [ω]× + c ω ωᵀ`` for per-vector scalars a, b, and c."""
        x, y, z = vectors[..., 0], vectors[..., 1], vectors[..., 2]
        bx, by, bz = skew_scales * x, skew_scales * y, skew_scales * z
        cx, cy, cz = outer_scales * x, outer_scales * y, outer_scales * z
        cxy, cxz, cyz = cx * y, cx * z, cy * z
        matrices = np.empty((*vectors.shape[:-1], 3, 3), dtype=np.float64)
        matrices[..., 0, 0] = identity_scales + cx * x
        matrices[..., 0, 1] = cxy - bz
        matrices[..., 0, 2] = cxz + by
        matrices[..., 1, 0] = cxy + bz
        matrices[..., 1, 1] = identity_scales + cy * y
        matrices[..., 1, 2] = cyz - bx
        matrices[..., 2, 0] = cxz - by
        matrices[..., 2, 1] = cyz + bx
        matrices[..., 2, 2] = identity_scales + cz * z
        return matrices
