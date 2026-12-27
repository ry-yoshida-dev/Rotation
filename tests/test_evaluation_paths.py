"""Tests that the float, small-stack, and long-stack evaluation paths of the kernels agree."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest
from array_type import FloatArray

import rotation
from rotation import (
    ExponentialMap,
    Quaternions,
    ResidualNorm,
    RotationDistance,
    RotationMatrices,
    RotationMatrix,
    RotationVector,
    RotationVectors,
    ShortestArc,
    SpecialOrthogonalAlgebra,
    UnitQuaternionAlgebra,
)
from rotation.algebra.evaluation_path import CHUNK_ROWS
from rotation.algebra.polynomial import (
    BILINEAR_TENSOR_ROWS,
    QUADRATIC_TENSOR_ROWS,
    BilinearMap,
    QuadraticMap,
    QuaternionPolynomials,
)

# Lengths on both sides of every path boundary: floats (1), row-major outer products
# up to the quadratic and bilinear limits, component-major products beyond, and more
# than one chunk.
LENGTHS = [
    1,
    2,
    QUADRATIC_TENSOR_ROWS,
    QUADRATIC_TENSOR_ROWS + 1,
    BILINEAR_TENSOR_ROWS,
    BILINEAR_TENSOR_ROWS + 1,
    CHUNK_ROWS + 3,
]


ULPS = 4.0 * float(np.finfo(np.float64).eps)
"""Relative difference of a few ulps, which separate libm from NumPy's vectorized functions."""


def random_vectors(count: int, seed: int = 0) -> FloatArray:
    generator = np.random.default_rng(seed)
    return generator.standard_normal((count, 3)) * 2.0


def random_quaternions(count: int, seed: int = 1) -> FloatArray:
    generator = np.random.default_rng(seed)
    quaternions = generator.standard_normal((count, 4))
    return quaternions / np.linalg.norm(quaternions, axis=1, keepdims=True)


def assert_rowwise(
    kernel: Callable[[FloatArray], FloatArray], inputs: FloatArray, atol: float
) -> None:
    """Check that a stack gives the same rows as each element evaluated alone, to a few ulps."""
    stacked = kernel(inputs)
    for index in (0, len(inputs) // 2, len(inputs) - 1):
        single = kernel(inputs[index, ...])
        np.testing.assert_allclose(stacked[index, ...], single, rtol=ULPS, atol=atol)
        one = kernel(inputs[index : index + 1, ...])
        np.testing.assert_allclose(one[0, ...], single, rtol=ULPS, atol=atol)


class TestPolynomialMaps:
    def test_bilinear_tensor_reproduces_the_formula(self) -> None:
        """
        Verify the derived Hamilton tensor against the formula at every length.

        Output: agreement to 1e-15 for the tensor, formula, and chunked paths.
        """
        product = BilinearMap(QuaternionPolynomials.product, 4, 4)
        for count in LENGTHS:
            left, right = random_quaternions(count, 2), random_quaternions(count, 3)
            columns = QuaternionPolynomials.product(
                [left[:, index] for index in range(4)],
                [right[:, index] for index in range(4)],
            )
            np.testing.assert_allclose(
                product(left, right), np.stack(columns, axis=-1), rtol=0.0, atol=1e-15
            )

    def test_bilinear_map_broadcasts_one_operand(self) -> None:
        """
        Verify a single left operand against a stack on the right.

        Output: the same rows as the operand repeated.
        """
        product = BilinearMap(QuaternionPolynomials.product, 4, 4)
        right = random_quaternions(CHUNK_ROWS + 3)
        left = random_quaternions(1)[0, ...]
        repeated = np.repeat(left[np.newaxis], len(right), axis=0)
        np.testing.assert_allclose(
            product(left, right), product(repeated, right), rtol=0.0, atol=1e-15
        )

    def test_quadratic_map_reproduces_the_formula(self) -> None:
        """
        Verify the polarized matrix coefficients against the formula, values and ratios.

        Input: quaternions of norm 0.5 to 2.
        Output: agreement to a few ulps at every length.
        """
        matrix = QuadraticMap(QuaternionPolynomials.scaled_matrix, 4)
        for count in LENGTHS:
            scales = np.linspace(0.5, 2.0, count)[:, np.newaxis]
            quaternions = random_quaternions(count) * scales
            columns = np.stack(
                QuaternionPolynomials.scaled_matrix(
                    [quaternions[:, index] for index in range(4)]
                ),
                axis=-1,
            )
            np.testing.assert_allclose(
                matrix(quaternions), columns, rtol=0.0, atol=4e-15
            )
            np.testing.assert_allclose(
                matrix.ratios(quaternions),
                columns[:, :9] / columns[:, 9:],
                rtol=0.0,
                atol=1e-15,
            )

    def test_quadratic_map_accepts_any_memory_order_and_shape(self) -> None:
        """
        Verify F-ordered and multi-axis stacks.

        Output: the same values as the C-ordered flat stack.
        """
        matrix = QuadraticMap(QuaternionPolynomials.scaled_matrix, 4)
        quaternions = random_quaternions(200)
        expected = matrix(quaternions)
        np.testing.assert_array_equal(matrix(np.asfortranarray(quaternions)), expected)
        np.testing.assert_array_equal(
            matrix(quaternions.reshape(10, 20, 4)), expected.reshape(10, 20, 10)
        )


class TestKernelPaths:
    @pytest.mark.parametrize("count", LENGTHS)
    def test_exponential_map_paths_agree(self, count: int) -> None:
        """
        Verify exp, log, angles, and reduce for one vector, a stack of one, and stacks.

        Output: rows equal to the single evaluations within a few ulps.
        """
        vectors = random_vectors(count)
        assert_rowwise(ExponentialMap.to_wxyz, vectors, 1e-15)
        assert_rowwise(ExponentialMap.to_matrices, vectors, 2e-15)
        assert_rowwise(ExponentialMap.angles, vectors, 1e-15)
        assert_rowwise(ExponentialMap.reduce, vectors * 3.0, 4e-15)
        assert_rowwise(ExponentialMap.from_wxyz, random_quaternions(count), 2e-15)
        assert_rowwise(
            ExponentialMap.from_matrices, ExponentialMap.to_matrices(vectors), 2e-15
        )

    @pytest.mark.parametrize("count", LENGTHS)
    def test_quaternion_paths_agree(self, count: int) -> None:
        """
        Verify the quaternion kernels for one quaternion, a stack of one, and stacks.

        Output: rows equal to the single evaluations within a few ulps.
        """
        quaternions = random_quaternions(count)
        others = random_quaternions(count, 5)
        assert_rowwise(UnitQuaternionAlgebra.to_matrices, quaternions * 1.5, 8e-16)
        assert_rowwise(UnitQuaternionAlgebra.angles, quaternions, 1e-15)
        assert_rowwise(UnitQuaternionAlgebra.normalize, quaternions * 3.0, 4e-16)
        assert_rowwise(
            UnitQuaternionAlgebra.from_matrices,
            UnitQuaternionAlgebra.to_matrices(quaternions),
            8e-16,
        )
        assert_rowwise(
            SpecialOrthogonalAlgebra.angles,
            UnitQuaternionAlgebra.to_matrices(others),
            1e-15,
        )
        for kernel in (UnitQuaternionAlgebra.multiply, UnitQuaternionAlgebra.relative):
            stacked = kernel(quaternions, others)
            for index in (0, count - 1):
                single = kernel(quaternions[index, ...], others[index, ...])
                np.testing.assert_allclose(
                    stacked[index, ...], single, rtol=0.0, atol=4e-16
                )

    def test_relative_product_is_conjugate_product(self) -> None:
        """
        Verify conj(l) ⊗ r without forming the conjugate.

        Output: equal to multiply(conjugate(l), r).
        """
        left, right = random_quaternions(100), random_quaternions(100, 4)
        np.testing.assert_allclose(
            UnitQuaternionAlgebra.relative(left, right),
            UnitQuaternionAlgebra.multiply(
                UnitQuaternionAlgebra.conjugate(left), right
            ),
            rtol=0.0,
            atol=4e-16,
        )

    def test_shortest_arc_paths_agree(self) -> None:
        """
        Verify the float path of the shortest arc, including parallel and opposite pairs.

        Output: the stacked kernel's rows.
        """
        sources = np.array(
            [[1.0, 2.0, 3.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [1.0, 1.0, 0.0]]
        )
        targets = np.array(
            [[-2.0, 1.0, 0.5], [3.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 0.0]]
        )
        stacked = ShortestArc.to_wxyz(sources, targets)
        for index in range(len(sources)):
            single = ShortestArc.to_wxyz(sources[index, ...], targets[index, ...])
            np.testing.assert_allclose(
                stacked[index, ...], single, rtol=0.0, atol=4e-16
            )

    def test_tiny_vectors_keep_their_direction(self) -> None:
        """
        Verify vectors far below the square root of the smallest normal number.

        Input: a rotation vector of length 1e-200, which a squared norm underflows.
        Output: half the vector as the quaternion's vector part, and the vector back.
        """
        vectors = np.array([[1e-200, -2e-200, 3e-200]])
        for value in (vectors, vectors[0, ...]):
            quaternion = ExponentialMap.to_wxyz(value)
            np.testing.assert_allclose(quaternion[..., 1:], 0.5 * value, rtol=1e-15)
            np.testing.assert_allclose(
                ExponentialMap.from_wxyz(quaternion), value, rtol=1e-15
            )

    def test_zero_vector_is_the_identity(self) -> None:
        """
        Verify the exact identity for the zero vector on every path.

        Output: [1, 0, 0, 0] and the zero vector back.
        """
        for count in (1, 2, 100):
            zeros = np.zeros((count, 3))
            quaternions = ExponentialMap.to_wxyz(zeros)
            np.testing.assert_array_equal(quaternions, [[1.0, 0.0, 0.0, 0.0]] * count)
            np.testing.assert_array_equal(ExponentialMap.from_wxyz(quaternions), zeros)


EDGE_VECTORS = np.array(
    [
        [0.0, 0.0, 0.0],
        [-0.0, 0.0, -0.0],
        [1e-300, -2e-300, 0.0],
        [1e-9, 0.0, 0.0],
        [0.0, 0.0, np.pi],
        [0.0, np.pi - 1e-12, 0.0],
        [np.inf, 0.0, 0.0],
        [np.nan, 0.0, 0.0],
    ]
)
"""Rotation vectors at the edges: zero, signed zero, tiny, near π, and non-finite."""

EDGE_QUATERNIONS = np.array(
    [
        [0.0, 0.0, 0.0, 0.0],
        [-0.0, 0.0, 0.0, 0.0],
        [1.0, 1e-300, 0.0, 0.0],
        [1e-17, 1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [np.inf, 0.0, 0.0, 0.0],
        [np.nan, 0.0, 0.0, 0.0],
    ]
)
"""Quaternions at the edges: zero, signed zero, θ ≈ 0, θ ≈ π, negative scalar, and non-finite."""

EDGE_PAIRS = [
    ([0.0, 0.0, 0.0], [0.0, -0.0, 0.0]),
    ([1.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
    ([1.0, 2.0, 3.0], [-0.0, -0.0, -0.0]),
    ([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]),
    ([1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]),
    ([1.0, 0.0, 0.0], [-1.0, 1e-300, 0.0]),
    ([np.inf, 0.0, 0.0], [0.0, 1.0, 0.0]),
    ([np.nan, 0.0, 0.0], [0.0, 1.0, 0.0]),
]
"""Direction pairs at the edges: zero vectors, signed zeros, parallel, opposite, nearly opposite, non-finite."""


def assert_same_policy(
    kernel: Callable[[FloatArray], FloatArray], inputs: FloatArray
) -> None:
    """Check that each edge input gives the same values, NaNs included, alone and in a stack."""
    with np.errstate(all="ignore"):
        stacked = kernel(inputs)
        for index in range(len(inputs)):
            single = kernel(inputs[index, ...])
            np.testing.assert_allclose(
                stacked[index, ...], single, rtol=ULPS, atol=0.0, equal_nan=True
            )


class TestEdgeInputPolicy:
    """
    Kernels follow one policy for every evaluation path: they never raise on numeric
    values, non-finite inputs give NaN where NumPy's arithmetic gives NaN, and
    degenerate inputs give the documented limits.
    """

    def test_exponential_map_paths_agree_at_the_edges(self) -> None:
        """
        Verify exp, log, angles, and reduce give the same results alone and stacked.

        Output: equal values and NaN patterns.
        """
        assert_same_policy(ExponentialMap.to_wxyz, EDGE_VECTORS)
        assert_same_policy(ExponentialMap.to_matrices, EDGE_VECTORS)
        assert_same_policy(ExponentialMap.angles, EDGE_VECTORS)
        assert_same_policy(ExponentialMap.reduce, EDGE_VECTORS)
        assert_same_policy(ExponentialMap.from_wxyz, EDGE_QUATERNIONS)
        # Lengths near the overflow threshold stay finite on both paths.
        assert_same_policy(ExponentialMap.angles, np.full((2, 3), 1e308))

    def test_quaternion_paths_agree_at_the_edges(self) -> None:
        """
        Verify normalization, matrices, angles, and Shepperd's method alone and stacked.

        Output: equal values and NaN patterns, NaN for the zero quaternion.
        """
        assert_same_policy(UnitQuaternionAlgebra.normalize, EDGE_QUATERNIONS)
        assert_same_policy(UnitQuaternionAlgebra.to_matrices, EDGE_QUATERNIONS)
        assert_same_policy(UnitQuaternionAlgebra.angles, EDGE_QUATERNIONS)
        with np.errstate(all="ignore"):
            matrices = UnitQuaternionAlgebra.to_matrices(EDGE_QUATERNIONS)
            zero = UnitQuaternionAlgebra.normalize(np.zeros(4))
        assert_same_policy(UnitQuaternionAlgebra.from_matrices, matrices)
        assert_same_policy(SpecialOrthogonalAlgebra.angles, matrices)
        assert np.isnan(zero).all()

    def test_shortest_arc_paths_agree_at_the_edges(self) -> None:
        """
        Verify the shortest arc alone and stacked, the identity for zero vectors.

        Output: equal values and NaN patterns; [1, 0, 0, 0] for any zero vector.
        """
        sources = np.array([source for source, _ in EDGE_PAIRS])
        targets = np.array([target for _, target in EDGE_PAIRS])
        with np.errstate(all="ignore"):
            stacked = ShortestArc.to_wxyz(sources, targets)
            for index in range(len(EDGE_PAIRS)):
                single = ShortestArc.to_wxyz(sources[index, ...], targets[index, ...])
                np.testing.assert_allclose(
                    stacked[index, ...], single, rtol=ULPS, atol=0.0, equal_nan=True
                )
        np.testing.assert_array_equal(
            stacked[:3], np.tile([1.0, 0.0, 0.0, 0.0], (3, 1))
        )


class TestContainers:
    def test_rotation_averager_is_exported_at_the_top_level(self) -> None:
        """
        Verify the public import path of the averager ABC.

        Output: the same class as rotation.estimation.RotationAverager.
        """
        assert rotation.RotationAverager is rotation.estimation.RotationAverager

    def test_mean_normalizes_loosely_normalized_quaternions(self) -> None:
        """
        Verify the mean of quaternions whose norms deviate within the accepted 1e-6.

        Output: the mean of the normalized quaternions.
        """
        quaternions = random_quaternions(50)
        loose = quaternions * (1.0 + np.linspace(-1e-6, 1e-6, 50))[:, np.newaxis]
        expected = Quaternions(value=quaternions, format=rotation.QuaternionFormat.WXYZ)
        actual = Quaternions(value=loose, format=rotation.QuaternionFormat.WXYZ)
        for distance in RotationDistance:
            for norm in ResidualNorm:
                actual_mean = actual.mean(distance=distance, norm=norm)
                expected_mean = expected.mean(distance=distance, norm=norm)
                assert actual_mean.angle_to(expected_mean) < 1e-12

    def test_mean_of_a_long_batch_matches_the_short_batch_form(self) -> None:
        """
        Verify the chunked scatter matrix against one computed in a single product.

        Output: the same mean within 1e-12 rad.
        """
        quaternions = random_quaternions(3 * CHUNK_ROWS + 5)
        batch = Quaternions(value=quaternions, format=rotation.QuaternionFormat.WXYZ)
        scatter = quaternions.T @ quaternions
        expected = np.linalg.eigh(scatter).eigenvectors[:, -1]
        mean = batch.mean()
        assert (
            UnitQuaternionAlgebra.angles(
                UnitQuaternionAlgebra.relative(mean.wxyz, expected)
            )
            < 1e-12
        )

    def test_derived_rotations_skip_validation_but_stay_read_only(self) -> None:
        """
        Verify conversions, which are valid by construction, store read-only values.

        Output: read-only values of the target class, and elements of a batch.
        """
        source = RotationVector(value=np.array([0.1, -0.2, 0.3]))
        matrix = RotationMatrix.from_rotation(source)
        assert type(matrix) is RotationMatrix
        assert not matrix.value.flags.writeable
        batch = RotationMatrices.from_rotation(RotationVectors(value=random_vectors(5)))
        element = batch[2]
        assert type(element) is RotationMatrix
        assert not element.value.flags.writeable
        np.testing.assert_array_equal(element.value, batch.value[2, ...])

    def test_conversion_into_a_subclass_with_a_default_field_uses_its_constructor(
        self,
    ) -> None:
        """
        Verify a subclass that adds a field with a default.

        Output: an instance of the subclass with the default filled in.
        """

        @dataclass(frozen=True, eq=False)
        class LabeledMatrix(RotationMatrix):
            label: str = "body"

        converted = LabeledMatrix.from_rotation(RotationVector.identity())
        assert isinstance(converted, LabeledMatrix)
        assert converted.label == "body"

    def test_cached_angles_are_read_only(self) -> None:
        """
        Verify the cached angles of a batch cannot be modified in place.

        Output: a read-only array equal to a fresh computation.
        """
        batch = RotationMatrices.from_rotation(RotationVectors(value=random_vectors(4)))
        angles = batch.angles
        assert not angles.flags.writeable
        np.testing.assert_allclose(
            angles, SpecialOrthogonalAlgebra.angles(batch.value), rtol=0.0, atol=0.0
        )
