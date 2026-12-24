"""Tests for derivatives of rotated vectors, rotation vector Jacobians, interpolation, and projection."""

from __future__ import annotations

import numpy as np
import pytest

from rotation import (
    BatchRotation,
    ExponentialMap,
    NearestRotationSolver,
    Perturbation,
    Quaternion,
    QuaternionFormat,
    Quaternions,
    RotationMatrices,
    RotationMatrix,
    RotationVector,
    RotationVectors,
    SingleRotation,
)

STEP = 1e-6


def perturbed(
    rotation: RotationMatrix, delta: np.ndarray, perturbation: Perturbation
) -> np.ndarray:
    increment = ExponentialMap.to_matrices(delta)
    match perturbation:
        case Perturbation.LEFT:
            return increment @ rotation.value
        case Perturbation.RIGHT:
            return rotation.value @ increment
        case Perturbation.ROTATION_VECTOR:
            return ExponentialMap.to_matrices(rotation.rotation_vector + delta)


class TestApplyJacobian:
    @pytest.mark.parametrize("perturbation", list(Perturbation))
    @pytest.mark.parametrize(
        "representation", [RotationMatrix, RotationVector, Quaternion]
    )
    def test_matches_finite_differences(
        self, perturbation: Perturbation, representation: type[SingleRotation]
    ) -> None:
        """
        Verify ∂(R v)/∂δ against central differences for each perturbation.

        Input: a random rotation and four vectors.
        Output: Jacobians with shape (4, 3, 3) equal to the differences to 1e-8.
        """
        generator = np.random.default_rng(0)
        rotation = representation.random(generator)
        matrix = RotationMatrix.from_rotation(rotation)
        vectors = generator.standard_normal((4, 3))
        jacobians = rotation.apply_jacobian(vectors, perturbation)
        assert jacobians.shape == (4, 3, 3)
        for index in range(3):
            delta = np.zeros(3)
            delta[index] = STEP
            difference = (
                vectors @ perturbed(matrix, delta, perturbation).T
                - vectors @ perturbed(matrix, -delta, perturbation).T
            ) / (2.0 * STEP)
            np.testing.assert_allclose(jacobians[:, :, index], difference, atol=1e-8)

    @pytest.mark.parametrize("perturbation", list(Perturbation))
    def test_batch_matches_single(self, perturbation: Perturbation) -> None:
        """
        Verify a batch pairs rotations with vectors, or broadcasts one vector.

        Output: shape (5, 3, 3) and the single results.
        """
        generator = np.random.default_rng(1)
        rotations = RotationVectors.random(5, generator)
        vectors = generator.standard_normal((5, 3))
        jacobians = rotations.apply_jacobian(vectors, perturbation)
        first = vectors[0, ...]
        shared = rotations.apply_jacobian(first, perturbation)
        for index, rotation in enumerate(rotations):
            np.testing.assert_allclose(
                jacobians[index, ...],
                rotation.apply_jacobian(vectors[index, ...], perturbation),
                atol=1e-15,
            )
            np.testing.assert_allclose(
                shared[index, ...],
                rotation.apply_jacobian(first, perturbation),
                atol=1e-15,
            )

    def test_capability(self) -> None:
        """
        Verify which perturbations act by composition.

        Output: LEFT and RIGHT only.
        """
        assert [p.is_group_perturbation for p in Perturbation] == [True, True, False]


class TestRotationVectorJacobians:
    def test_single_and_batch_match_exponential_map(self) -> None:
        """
        Verify the Jacobian properties expose the exponential map's Jacobians.

        Output: equal arrays, read-only.
        """
        vectors = RotationVectors.random(3, np.random.default_rng(2))
        single = vectors[1]
        cases = [
            (
                vectors.left_jacobians,
                single.left_jacobian,
                ExponentialMap.left_jacobians,
            ),
            (
                vectors.right_jacobians,
                single.right_jacobian,
                ExponentialMap.right_jacobians,
            ),
            (
                vectors.inverse_left_jacobians,
                single.inverse_left_jacobian,
                ExponentialMap.inverse_left_jacobians,
            ),
            (
                vectors.inverse_right_jacobians,
                single.inverse_right_jacobian,
                ExponentialMap.inverse_right_jacobians,
            ),
        ]
        for batch, element_jacobian, function in cases:
            np.testing.assert_array_equal(batch, function(vectors.value))
            assert not batch.flags.writeable
            np.testing.assert_array_equal(element_jacobian, batch[1, ...])


class TestSlerp:
    @pytest.mark.parametrize(
        "representation", [RotationMatrix, RotationVector, Quaternion]
    )
    def test_endpoints_and_midpoint(self, representation: type[SingleRotation]) -> None:
        """
        Verify slerp passes through both ends and halves the angle in the middle.

        Output: self at 0, other at 1, and equal angles to both at 0.5.
        """
        generator = np.random.default_rng(3)
        start = representation.random(generator)
        end = RotationMatrix.random(generator)
        assert start.slerp(end, 0.0).is_close(start, atol=1e-12)
        assert start.slerp(end, 1.0).is_close(end, atol=1e-12)
        middle = start.slerp(end, 0.5)
        assert isinstance(middle, representation)
        assert middle.angle_to(start) == pytest.approx(start.angle_to(end) / 2.0)
        assert middle.angle_to(end) == pytest.approx(start.angle_to(end) / 2.0)

    def test_batch_fractions(self) -> None:
        """
        Verify per-rotation fractions and a shared end rotation.

        Output: each result equals the single slerp with its fraction.
        """
        generator = np.random.default_rng(4)
        starts = Quaternions.random(4, generator)
        end = Quaternion.random(generator)
        fractions = np.array([0.0, 0.25, 0.5, 2.0])
        results = starts.slerp(end, fractions)
        for index in range(4):
            assert results[index].is_close(
                starts[index].slerp(end, float(fractions[index, ...])), atol=1e-12
            )

    def test_batch_rejects_fraction_shape(self) -> None:
        """
        Verify fractions must be a scalar or one per rotation.

        Output: ValueError.
        """
        with pytest.raises(ValueError, match="fractions"):
            _ = Quaternions.identity(2).slerp(Quaternion.identity(), [0.5, 0.5, 0.5])


class TestPowerAndInverse:
    @pytest.mark.parametrize(
        "batch_class", [RotationMatrices, RotationVectors, Quaternions]
    )
    def test_integer_powers_are_repeated_composition(
        self, batch_class: type[BatchRotation[SingleRotation]]
    ) -> None:
        """
        Verify r ** 3 = r @ r @ r and r ** -2 = (r @ r).inverse.

        Output: close rotations.
        """
        rotations = batch_class.random(6, np.random.default_rng(5))
        assert np.all(
            (rotations**3).is_close(rotations @ rotations @ rotations, atol=1e-12)
        )
        assert np.all(
            (rotations**-2).is_close((rotations @ rotations).inverse, atol=1e-12)
        )

    def test_exact_special_exponents(self) -> None:
        """
        Verify r ** 1 and r ** -1 are exact for matrices and quaternions.

        Output: the stored value and its transpose, bit for bit.
        """
        matrix = RotationMatrix.random(np.random.default_rng(6))
        np.testing.assert_array_equal((matrix**1).value, matrix.value)
        np.testing.assert_array_equal((matrix**-1).value, matrix.value.T)
        quaternion = Quaternion(
            value=np.array([-0.5, 0.5, 0.5, 0.5]), format=QuaternionFormat.WXYZ
        )
        np.testing.assert_array_equal((quaternion**1).value, quaternion.value)

    def test_rotation_vector_inverse_is_reduced_negation(self) -> None:
        """
        Verify the inverse of a rotation vector negates it, reduced to [0, π].

        Output: -v for |v| <= π, and the negated wrapped vector beyond.
        """
        short = RotationVector(value=np.array([0.1, -0.2, 0.3]))
        np.testing.assert_array_equal(short.inverse.value, -short.value)
        long = RotationVector(value=np.array([0.0, 0.0, 4.0]))
        np.testing.assert_allclose(long.inverse.value, [0.0, 0.0, 2.0 * np.pi - 4.0])


class TestFromApproximateMatrix:
    @pytest.mark.parametrize("solver", list(NearestRotationSolver))
    def test_solvers_agree(self, solver: NearestRotationSolver) -> None:
        """
        Verify every solver returns the closest rotation that SVD returns.

        Output: rotation matrices equal to 1e-12.
        """
        noisy = np.random.default_rng(7).standard_normal((5, 3, 3))
        projected = RotationMatrices.from_approximate_matrices(noisy, solver)
        reference = RotationMatrices.from_approximate_matrices_by_svd(noisy)
        np.testing.assert_allclose(projected.value, reference.value, atol=1e-12)

    def test_qr_keeps_the_first_column(self) -> None:
        """
        Verify Gram–Schmidt keeps the direction of the first column.

        Output: rotation matrices whose x-axes are the normalized first columns.
        """
        noisy = np.random.default_rng(7).standard_normal((5, 3, 3))
        projected = RotationMatrices.from_approximate_matrices_by_qr(noisy)
        first_columns = noisy[:, :, 0] / np.linalg.norm(
            noisy[:, :, 0], axis=1, keepdims=True
        )
        np.testing.assert_allclose(projected.x_axes, first_columns, atol=1e-15)

    def test_qr_rejects_dependent_columns(self) -> None:
        """
        Verify QR needs independent first two columns.

        Output: ValueError.
        """
        with pytest.raises(ValueError, match="independent"):
            _ = RotationMatrix.from_approximate_matrix_by_qr(
                [[1.0, 2.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
            )
