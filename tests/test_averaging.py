"""Tests for the mean rotation methods."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rotation import (
    ConvergenceCriteria,
    ExponentialMap,
    Quaternion,
    Quaternions,
    ResidualNorm,
    RotationDistance,
    RotationMatrices,
    RotationMatrix,
    RotationVectors,
    UnitQuaternionAlgebra,
)


def noisy_rotations(count: int, spread: float, seed: int = 0) -> Quaternions:
    generator = np.random.default_rng(seed)
    center = Quaternion.random(generator)
    noise = RotationVectors(value=spread * generator.standard_normal((count, 3)))
    return Quaternions.from_rotation(noise) @ center


def tangent_sum(
    rotations: Quaternions, mean: Quaternion, *, is_normalized: bool
) -> np.ndarray:
    relative = UnitQuaternionAlgebra.multiply(
        UnitQuaternionAlgebra.conjugate(mean.wxyz), rotations.wxyz
    )
    tangents = ExponentialMap.from_wxyz(relative)
    if is_normalized:
        tangents = tangents / np.linalg.norm(tangents, axis=1, keepdims=True)
    return np.sum(tangents, axis=0)


class TestMeanMethods:
    def test_chordal_l2_matches_scipy(self) -> None:
        """
        Verify the default mean equals SciPy's chordal L2 mean, weighted.

        Output: the same rotation to 1e-14.
        """
        rotations = noisy_rotations(30, 0.5)
        weights = np.random.default_rng(1).uniform(0.0, 1.0, 30)
        reference = Rotation.from_quat(rotations.wxyz, scalar_first=True).mean(weights)
        mean = rotations.mean(weights)
        assert (
            mean.angle_to(
                Quaternion(
                    value=reference.as_quat(scalar_first=True), format=mean.format
                )
            )
            < 1e-14
        )

    def test_chordal_l2_minimizes_frobenius_distance(self) -> None:
        """
        Verify the chordal mean is the projection of the summed matrices.

        Output: equal to the SVD projection of Σ R_i.
        """
        rotations = RotationMatrices.from_rotation(noisy_rotations(20, 1.0))
        projected = RotationMatrix.from_approximate_matrix(
            np.sum(rotations.value, axis=0)
        )
        assert rotations.mean().is_close(projected, atol=1e-13)

    def test_geodesic_l2_zeroes_the_tangent_sum(self) -> None:
        """
        Verify the Karcher mean is a stationary point of Σ θ(R, R_i)².

        Output: the tangent vectors at the mean sum to zero.
        """
        rotations = noisy_rotations(40, 0.6)
        mean = rotations.mean(distance=RotationDistance.GEODESIC)
        assert np.linalg.norm(tangent_sum(rotations, mean, is_normalized=False)) < 1e-10

    def test_geodesic_l1_zeroes_the_unit_tangent_sum(self) -> None:
        """
        Verify the geodesic median is a stationary point of Σ θ(R, R_i).

        Output: the unit tangent vectors at the median sum to nearly zero.
        """
        rotations = noisy_rotations(41, 0.4, seed=2)
        mean = rotations.mean(
            distance=RotationDistance.GEODESIC,
            norm=ResidualNorm.L1,
            criteria=ConvergenceCriteria(max_iterations=2000, tolerance=1e-14),
        )
        assert np.linalg.norm(tangent_sum(rotations, mean, is_normalized=True)) < 1e-6

    def test_geodesic_l1_resists_outliers(self) -> None:
        """
        Verify the median stays near the inliers while the L2 means are dragged away.

        Input: 20 rotations within 0.01 rad of the identity and 8 random outliers.
        Output: the median within 0.01 rad of the identity, unlike the chordal mean.
        """
        inliers = Quaternions.from_rotation(
            RotationVectors(
                value=0.005 * np.random.default_rng(3).standard_normal((20, 3))
            )
        )
        outliers = Quaternions.random(8, np.random.default_rng(4))
        rotations = Quaternions.from_rotations([*inliers, *outliers])
        identity = Quaternion.identity()
        assert (
            rotations.mean(
                distance=RotationDistance.GEODESIC, norm=ResidualNorm.L1
            ).angle_to(identity)
            < 0.01
        )
        assert rotations.mean(norm=ResidualNorm.L1).angle_to(identity) < 0.01
        assert rotations.mean().angle_to(identity) > 0.05

    def test_geodesic_l1_stops_at_a_dominant_rotation(self) -> None:
        """
        Verify the median is a data rotation that carries more than half the weight.

        Output: exactly that rotation, the iteration not oscillating around it.
        """
        rotations = noisy_rotations(5, 0.5, seed=5)
        weights = [10.0, 1.0, 1.0, 1.0, 1.0]
        median = rotations.mean(
            weights, distance=RotationDistance.GEODESIC, norm=ResidualNorm.L1
        )
        assert median.angle_to(rotations[0]) < 1e-9

    @pytest.mark.parametrize("distance", list(RotationDistance))
    @pytest.mark.parametrize("lighter_weight", [0.5, 0.99, 0.9999])
    def test_median_of_two_rotations_is_the_heavier_one(
        self, distance: RotationDistance, lighter_weight: float
    ) -> None:
        """
        Verify the median of two rotations 1 radian apart, which Weiszfeld's iteration only approaches slowly.

        Output: the heavier rotation, however close the weights are.
        """
        rotations = RotationVectors(value=np.array([[0.0, 0.0, 0.2], [0.0, 0.0, 1.2]]))
        median = rotations.mean([1.0, lighter_weight], distance, ResidualNorm.L1)
        assert median.is_close(rotations[0], atol=1e-12)

    def test_geodesic_median_of_two_equal_rotations_is_their_middle(self) -> None:
        """
        Verify a tie between all rotations on the way from one to the other is settled symmetrically.

        Output: the rotation halfway.
        """
        rotations = RotationVectors(value=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))
        median = rotations.mean(
            distance=RotationDistance.GEODESIC, norm=ResidualNorm.L1
        )
        np.testing.assert_allclose(median.value, [0.0, 0.0, 0.5], atol=1e-12)

    @pytest.mark.parametrize("distance", list(RotationDistance))
    def test_median_converges_within_the_default_criteria(
        self, distance: RotationDistance
    ) -> None:
        """
        Verify medians of few unequally weighted rotations, on which Weiszfeld's iteration alone needs thousands of updates.

        Output: the median that far more updates give, to 1e-9 radians.
        """
        generator = np.random.default_rng(3)
        many = ConvergenceCriteria(max_iterations=5000)
        for seed in range(30):
            count = int(generator.integers(3, 9))
            rotations = noisy_rotations(count, 0.5, seed)
            weights = generator.uniform(0.1, 3.0, count)
            median = rotations.mean(weights, distance, ResidualNorm.L1)
            reference = rotations.mean(weights, distance, ResidualNorm.L1, many)
            assert median.is_close(reference, atol=1e-9)

    @pytest.mark.parametrize("distance", list(RotationDistance))
    def test_median_leaves_a_rotation_that_is_not_the_median(
        self, distance: RotationDistance
    ) -> None:
        """
        Verify a start exactly on a light rotation, midway between unequal groups of rotations.

        Output: the rotation that holds more than half of the weight.
        """
        angles = np.array([-0.2, 0.0, 0.5])
        light = 2.05 * math.sin(0.2) / math.sin(0.5)
        rotations = RotationVectors(value=np.outer(angles, [0.0, 0.0, 1.0]))
        median = rotations.mean([2.05, 0.9, light], distance, ResidualNorm.L1)
        assert median.is_close(rotations[0], atol=1e-12)

    @pytest.mark.parametrize("distance", list(RotationDistance))
    @pytest.mark.parametrize("norm", list(ResidualNorm))
    def test_methods_agree_on_concentrated_rotations(
        self, distance: RotationDistance, norm: ResidualNorm
    ) -> None:
        """
        Verify every method returns the common rotation of identical inputs.

        Output: the rotation itself, in the batch's single representation.
        """
        rotation = Quaternion.random(np.random.default_rng(6))
        rotations = RotationVectors.from_rotations([rotation] * 4)
        mean = rotations.mean(distance=distance, norm=norm)
        assert mean.is_close(rotation, atol=1e-12)

    def test_chordal_l1_minimizes_the_sum_of_chordal_distances(self) -> None:
        """
        Verify the chordal median does not increase under small perturbations.

        Output: Σ w_i |R - R_i|_F at the median below its value at nearby rotations.
        """
        rotations = noisy_rotations(31, 0.5, seed=8)
        weights = np.random.default_rng(9).uniform(0.5, 1.5, 31)
        median = rotations.mean(
            weights,
            norm=ResidualNorm.L1,
            criteria=ConvergenceCriteria(max_iterations=2000, tolerance=1e-14),
        )

        def objective(candidate: Quaternion) -> float:
            differences = rotations.rotation_matrix - candidate.rotation_matrix
            return float(weights @ np.linalg.norm(differences, axis=(1, 2)))

        steps = RotationVectors(
            value=1e-4 * np.random.default_rng(10).standard_normal((20, 3))
        )
        best = objective(median)
        for step in steps:
            assert best <= objective(Quaternion.from_rotation(step @ median)) + 1e-12

    def test_robustness_flags(self) -> None:
        """
        Verify only the L1 norm is robust.

        Output: is_robust False for L2 and True for L1.
        """
        assert [norm.is_robust for norm in ResidualNorm] == [False, True]


class TestConvergenceCriteria:
    @pytest.mark.parametrize(
        ("max_iterations", "tolerance", "match"),
        [
            (0, 1e-12, "max_iterations"),
            (10, 0.0, "tolerance"),
            (10, 4.0, "tolerance"),
            (10, np.inf, "tolerance"),
            (10, np.nan, "tolerance"),
        ],
    )
    def test_rejects_invalid_limits(
        self, max_iterations: int, tolerance: float, match: str
    ) -> None:
        """
        Verify non-positive limits are rejected.

        Output: ValueError naming the limit.
        """
        with pytest.raises(ValueError, match=match):
            _ = ConvergenceCriteria(max_iterations=max_iterations, tolerance=tolerance)

    def test_rejects_non_integer_max_iterations(self) -> None:
        """
        Verify limits of the wrong type, as a config file could give.

        Output: TypeError.
        """
        for max_iterations in (2.5, True):
            with pytest.raises(TypeError, match="max_iterations"):
                _ = ConvergenceCriteria(max_iterations=max_iterations)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
