"""Tests for the exponential map, its logarithm, its Jacobians, and their coefficients."""

from __future__ import annotations

import math
from fractions import Fraction
from math import factorial

import numpy as np
import pytest
from array_type import FloatArray
from scipy.spatial.transform import Rotation

from rotation import (
    ExponentialMap,
    RodriguesCoefficients,
    SpecialOrthogonalAlgebra,
    UnitQuaternionAlgebra,
)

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


class TestCoefficients:
    def test_sine_remainder_ratio_matches_exact_series(self) -> None:
        """
        Verify (θ - sin θ) / θ³ to a few ulps on both sides of the series switch.

        Input: angles from 1e-6 to 1.5, as exact fractions in the reference.
        Output: relative error below 4e-16 against 30 exact rational terms.
        """
        terms = [Fraction(-1 if k % 2 else 1, factorial(2 * k + 3)) for k in range(30)]
        angle: float
        for angle in [1e-6, 1e-3, 0.5, 0.999, 1.0, 1.001, 1.5]:
            reference = exact_series(Fraction(angle), terms)
            value = float(RodriguesCoefficients.sine_remainder_ratio(np.array(angle)))
            assert value == pytest.approx(reference, rel=4e-16)

    def test_cotangent_ratio_matches_direct_formula_away_from_zero(self) -> None:
        """
        Verify the inverse-Jacobian coefficient is continuous at the series switch.

        Output: the series and the direct formula agree to 1e-15 at θ = 2.
        """
        below = float(
            RodriguesCoefficients.cotangent_ratio(np.array(math.nextafter(2.0, 0.0)))
        )
        above = float(RodriguesCoefficients.cotangent_ratio(np.array(2.0)))
        assert below == pytest.approx(above, rel=1e-15)
        direct = (1.0 - 1.0 / math.tan(1.0)) / 4.0
        assert above == pytest.approx(direct, rel=1e-15)

    def test_limits_at_zero(self) -> None:
        """
        Verify each coefficient takes its limit at exactly zero.

        Output: 1, 1/2, 1/2, 1/6, and 1/12.
        """
        zero = np.array(0.0)
        assert float(RodriguesCoefficients.sine_ratio(zero)) == 1.0
        assert float(RodriguesCoefficients.half_sine_ratio(zero)) == 0.5
        assert float(RodriguesCoefficients.cosine_ratio(zero)) == 0.5
        assert float(RodriguesCoefficients.sine_remainder_ratio(zero)) == 1.0 / 6.0
        assert float(RodriguesCoefficients.cotangent_ratio(zero)) == 1.0 / 12.0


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


class TestJacobians:
    @pytest.mark.parametrize("angle", [0.0, 1e-9, 1e-3, 0.7, 2.5, 3.1])
    def test_left_and_right_jacobians_match_finite_differences(
        self, angle: float
    ) -> None:
        """
        Verify exp(ω + δ) ≈ exp(J_l δ) exp(ω) ≈ exp(ω) exp(J_r δ) column by column.

        Output: central differences of the logarithm equal the Jacobians to 1e-8.
        """
        vector = axes(1, seed=3)[0, ...] * angle
        rotation = ExponentialMap.to_matrices(vector)
        step = 1e-6
        left = np.empty((3, 3))
        right = np.empty((3, 3))
        for index in range(3):
            offset = np.zeros(3)
            offset[index] = step
            plus = ExponentialMap.to_matrices(vector + offset)
            minus = ExponentialMap.to_matrices(vector - offset)
            left[:, index] = (
                ExponentialMap.from_matrices(plus @ rotation.T)
                - ExponentialMap.from_matrices(minus @ rotation.T)
            ) / (2.0 * step)
            right[:, index] = (
                ExponentialMap.from_matrices(rotation.T @ plus)
                - ExponentialMap.from_matrices(rotation.T @ minus)
            ) / (2.0 * step)
        np.testing.assert_allclose(
            ExponentialMap.left_jacobians(vector), left, atol=1e-8
        )
        np.testing.assert_allclose(
            ExponentialMap.right_jacobians(vector), right, atol=1e-8
        )

    def test_inverse_jacobians_invert(self) -> None:
        """
        Verify the closed-form inverses against matrix inversion away from 2π.

        Output: J⁻¹ J = I to 1e-13 for angles up to 6.
        """
        vectors = (
            axes(7) * np.array([0.0, 1e-7, 0.5, 2.0, 3.1, 4.5, 6.0])[:, np.newaxis]
        )
        identity = np.broadcast_to(np.eye(3), (7, 3, 3))
        np.testing.assert_allclose(
            ExponentialMap.inverse_left_jacobians(vectors)
            @ ExponentialMap.left_jacobians(vectors),
            identity,
            atol=1e-13,
        )
        np.testing.assert_allclose(
            ExponentialMap.inverse_right_jacobians(vectors)
            @ ExponentialMap.right_jacobians(vectors),
            identity,
            atol=1e-13,
        )

    def test_left_jacobian_relates_left_and_right(self) -> None:
        """
        Verify J_l(ω) = R J_r(ω), the adjoint relation between the two Jacobians.

        Output: equal to 1e-15.
        """
        vectors = vectors_at_angles()
        np.testing.assert_allclose(
            ExponentialMap.left_jacobians(vectors),
            ExponentialMap.to_matrices(vectors)
            @ ExponentialMap.right_jacobians(vectors),
            atol=1e-15,
        )


class TestUnitQuaternionAlgebra:
    def test_hamilton_product_composes_matrices(self) -> None:
        """
        Verify R(p ⊗ q) = R(p) R(q) and associativity.

        Output: equal to 1e-15.
        """
        generator = np.random.default_rng(1)
        quaternions = UnitQuaternionAlgebra.normalize(
            generator.standard_normal((3, 50, 4))
        )
        p, q, r = (quaternions[index, ...] for index in range(3))
        np.testing.assert_allclose(
            UnitQuaternionAlgebra.to_matrices(UnitQuaternionAlgebra.multiply(p, q)),
            UnitQuaternionAlgebra.to_matrices(p) @ UnitQuaternionAlgebra.to_matrices(q),
            atol=1e-15,
        )
        np.testing.assert_allclose(
            UnitQuaternionAlgebra.multiply(UnitQuaternionAlgebra.multiply(p, q), r),
            UnitQuaternionAlgebra.multiply(p, UnitQuaternionAlgebra.multiply(q, r)),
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
            [
                np.eye(4),
                UnitQuaternionAlgebra.normalize(generator.standard_normal((100, 4))),
            ]
        )
        recovered = UnitQuaternionAlgebra.from_matrices(
            UnitQuaternionAlgebra.to_matrices(quaternions)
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
            UnitQuaternionAlgebra.canonical(
                np.array([[0.0, 0.0, -1.0, 0.0], [-0.6, -0.8, 0.0, 0.0]])
            ),
            [[0.0, 0.0, 1.0, 0.0], [0.6, 0.8, 0.0, 0.0]],
        )

    def test_trace_maximizers_are_closest_rotations(self) -> None:
        """
        Verify Davenport's q-method finds the SVD projection of arbitrary matrices.

        Output: the same rotation matrices to 1e-12, also for reflections.
        """
        matrices = np.random.default_rng(4).standard_normal((20, 3, 3))
        np.testing.assert_allclose(
            UnitQuaternionAlgebra.to_matrices(
                UnitQuaternionAlgebra.trace_maximizers(matrices)
            ),
            SpecialOrthogonalAlgebra.project_by_svd(matrices),
            atol=1e-12,
        )
