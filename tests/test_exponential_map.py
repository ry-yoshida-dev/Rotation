"""Tests for the exponential map, its logarithm, and the quaternion kernels."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
from array_type import FloatArray
from scipy.spatial.transform import Rotation

from rotation.algebra import ExponentialMap, UnitQuaternion

ANGLES = np.array(
    [0.0, 1e-300, 1e-15, 1e-8, 1e-4, 0.3, 1.0, 2.0, 3.0, np.pi - 1e-8, np.pi]
)


def axes(count: int, seed: int = 0) -> FloatArray:
    generator = np.random.default_rng(seed)
    directions = generator.standard_normal((count, 3))
    return directions / np.sqrt(np.sum(directions * directions, axis=1, keepdims=True))


def vectors_at_angles(angles: FloatArray = ANGLES) -> FloatArray:
    return axes(len(angles)) * angles[:, np.newaxis]


def exact_series(angle: Fraction, terms: list[Fraction]) -> float:
    return float(sum(term * angle ** (2 * index) for index, term in enumerate(terms)))


class TestExponentialAndLogarithm:
    def test_matrices_match_scipy(self) -> None:
        """
        Verify Rodrigues' formula against SciPy at every angle range.

        Output: matrices equal to 1e-15.
        """
        vectors = vectors_at_angles()
        np.testing.assert_allclose(
            ExponentialMap.to_matrices(vectors),
            Rotation.from_rotvec(vectors).as_matrix(),
            atol=1e-15,
        )

    def test_logarithm_inverts_exponential(self) -> None:
        """
        Verify log(exp(ω)) = ω for lengths in [0, π), through matrices and quaternions.

        Output: relative error below 1e-15 near zero and absolute below 1e-15 elsewhere.
        """
        vectors = vectors_at_angles(ANGLES[:-1])
        for recovered in (
            ExponentialMap.from_matrices(ExponentialMap.to_matrices(vectors)),
            ExponentialMap.from_wxyz(ExponentialMap.to_wxyz(vectors)),
        ):
            errors = np.linalg.norm(recovered - vectors, axis=1)
            scales = np.maximum(np.linalg.norm(vectors, axis=1), 1e-300)
            assert np.all((errors / scales < 1e-15) | (errors < 1e-15))

    def test_logarithm_of_half_turn_keeps_axis(self) -> None:
        """
        Verify the logarithm of a half turn recovers its axis up to sign.

        Input: exact half turns about the coordinate axes and a diagonal.
        Output: vectors of length π along the axis.
        """
        axes = np.concatenate([np.eye(3), np.full((1, 3), 1.0 / math.sqrt(3.0))])
        matrices = 2.0 * axes[:, :, np.newaxis] * axes[:, np.newaxis, :] - np.eye(3)
        vectors = ExponentialMap.from_matrices(matrices)
        np.testing.assert_allclose(
            np.sqrt(np.sum(vectors**2, axis=1)), np.pi, atol=1e-15
        )
        np.testing.assert_allclose(
            np.abs(np.sum(vectors * axes, axis=1)), np.pi, atol=1e-15
        )

    def test_reduce_wraps_long_vectors_only(self) -> None:
        """
        Verify reduction keeps short vectors bit for bit and wraps long ones.

        Output: the same array for lengths up to π, and 2π - 4 flipped for length 4.
        """
        short = np.array([[0.0, 0.0, np.pi], [0.1, 0.2, 0.3]])
        assert ExponentialMap.reduce(short) is short
        np.testing.assert_allclose(
            ExponentialMap.reduce(np.array([0.0, 0.0, 4.0])),
            [0.0, 0.0, 4.0 - 2.0 * np.pi],
        )

    def test_exponential_of_long_vector(self) -> None:
        """
        Verify the exponential accepts lengths beyond 2π.

        Output: exp(ω) equals exp(ω reduced by 2π).
        """
        vector = np.array([0.3, -0.4, 0.5])
        long = vector * (1.0 + 2.0 * np.pi / np.linalg.norm(vector))
        np.testing.assert_allclose(
            ExponentialMap.to_matrices(long),
            ExponentialMap.to_matrices(vector),
            atol=1e-14,
        )


class TestUnitQuaternion:
    def test_hamilton_product_composes_matrices(self) -> None:
        """
        Verify R(p ⊗ q) = R(p) R(q) and associativity.

        Output: equal to 1e-15.
        """
        generator = np.random.default_rng(1)
        quaternions = UnitQuaternion.normalize(generator.standard_normal((3, 50, 4)))
        p, q, r = (quaternions[index, ...] for index in range(3))
        np.testing.assert_allclose(
            UnitQuaternion.to_matrices(UnitQuaternion.multiply(p, q)),
            UnitQuaternion.to_matrices(p) @ UnitQuaternion.to_matrices(q),
            atol=1e-15,
        )
        np.testing.assert_allclose(
            UnitQuaternion.multiply(UnitQuaternion.multiply(p, q), r),
            UnitQuaternion.multiply(p, UnitQuaternion.multiply(q, r)),
            atol=1e-15,
        )

    def test_from_matrices_round_trip_at_every_branch(self) -> None:
        """
        Verify Shepperd's method recovers the quaternion whichever component is largest.

        Input: the identity, half turns about each axis, and random rotations.
        Output: ±q to 1e-15, with the largest component positive.
        """
        generator = np.random.default_rng(2)
        quaternions = np.concatenate(
            [np.eye(4), UnitQuaternion.normalize(generator.standard_normal((100, 4)))]
        )
        recovered = UnitQuaternion.from_matrices(
            UnitQuaternion.to_matrices(quaternions)
        )
        signs = np.sign(np.sum(recovered * quaternions, axis=1))
        np.testing.assert_allclose(
            recovered * signs[:, np.newaxis], quaternions, atol=1e-15
        )
        largest = np.argmax(np.abs(recovered), axis=1)
        assert np.all(recovered[np.arange(len(recovered)), largest] > 0.0)

    def test_canonical(self) -> None:
        """
        Verify the canonical sign: w > 0, or the first non-zero component positive.

        Output: [0, 0, 1, 0] from [0, 0, -1, 0], and [0.6, 0.8, 0, 0] from its negative.
        """
        np.testing.assert_array_equal(
            UnitQuaternion.canonical(
                np.array([[0.0, 0.0, -1.0, 0.0], [-0.6, -0.8, 0.0, 0.0]])
            ),
            [[0.0, 0.0, 1.0, 0.0], [0.6, 0.8, 0.0, 0.0]],
        )
