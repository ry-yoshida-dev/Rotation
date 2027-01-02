"""Tests that the array kernels evaluate stacks in float64 whatever the dtype of their input."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import numpy as np
import pytest
from array_type import FloatArray

from rotation import (
    ExponentialMap,
    RodriguesCoefficients,
    ShortestArc,
    SkewSymmetricConverter,
    SpecialOrthogonalAlgebra,
    UnitQuaternionAlgebra,
)

VECTORS: FloatArray = np.random.default_rng(0).standard_normal((100, 3))
QUATERNIONS: FloatArray = ExponentialMap.to_wxyz(VECTORS)
MATRICES: FloatArray = ExponentialMap.to_matrices(VECTORS)

KERNELS: list[tuple[Callable[[FloatArray], FloatArray], FloatArray]] = [
    (ExponentialMap.angles, VECTORS),
    (ExponentialMap.to_matrices, VECTORS),
    (ExponentialMap.to_wxyz, VECTORS),
    (ExponentialMap.reduce, 5.0 * VECTORS),
    (ExponentialMap.left_jacobians, VECTORS),
    (ExponentialMap.right_jacobians, VECTORS),
    (ExponentialMap.inverse_left_jacobians, VECTORS),
    (ExponentialMap.inverse_right_jacobians, VECTORS),
    (ExponentialMap.from_wxyz, QUATERNIONS),
    (ExponentialMap.from_matrices, MATRICES),
    (RodriguesCoefficients.sine_ratio, VECTORS),
    (RodriguesCoefficients.half_sine_ratio, VECTORS),
    (RodriguesCoefficients.cosine_ratio, VECTORS),
    (RodriguesCoefficients.sine_remainder_ratio, VECTORS),
    (RodriguesCoefficients.cotangent_ratio, VECTORS),
    (UnitQuaternionAlgebra.normalize, QUATERNIONS),
    (UnitQuaternionAlgebra.conjugate, QUATERNIONS),
    (UnitQuaternionAlgebra.canonical, QUATERNIONS),
    (UnitQuaternionAlgebra.to_matrices, QUATERNIONS),
    (UnitQuaternionAlgebra.from_matrices, MATRICES),
    (UnitQuaternionAlgebra.angles, QUATERNIONS),
    (UnitQuaternionAlgebra.trace_maximizers, MATRICES),
    (lambda values: UnitQuaternionAlgebra.multiply(values, values), QUATERNIONS),
    (lambda values: UnitQuaternionAlgebra.relative(values, values), QUATERNIONS),
    (SpecialOrthogonalAlgebra.determinants, MATRICES),
    (SpecialOrthogonalAlgebra.angles, MATRICES),
    (SpecialOrthogonalAlgebra.project_by_svd, MATRICES),
    (SpecialOrthogonalAlgebra.project_by_qr, MATRICES),
    (lambda values: ShortestArc.to_wxyz(values, values[::-1]), VECTORS),
]


@pytest.mark.parametrize("count", [3, 100])
@pytest.mark.parametrize("index", range(len(KERNELS)))
def test_single_precision_input_gives_the_double_precision_result(
    index: int, count: int
) -> None:
    """
    Verify each kernel on float32 input, on short and long stacks.

    Output: float64 arrays equal to those of the same values converted beforehand.
    """
    kernel, inputs = KERNELS[index]
    narrow = inputs[:count].astype(np.float32)
    actual = kernel(narrow)
    assert actual.dtype == np.float64
    np.testing.assert_array_equal(actual, kernel(narrow.astype(np.float64)))


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
@pytest.mark.parametrize("count", [2, 100])
def test_zero_vectors_of_any_dtype_are_the_identity(
    dtype: type[np.floating], count: int
) -> None:
    """
    Verify zero rotation vectors, whose division by the smallest float64 must not become 0 / 0.

    Output: identity matrices and quaternions, and zero vectors back.
    """
    vectors = np.zeros((count, 3), dtype=dtype)
    matrices = ExponentialMap.to_matrices(vectors)
    np.testing.assert_array_equal(matrices, np.tile(np.eye(3), (count, 1, 1)))
    quaternions = np.tile(np.array([1, 0, 0, 0], dtype=dtype), (count, 1))
    np.testing.assert_array_equal(ExponentialMap.to_wxyz(vectors), quaternions)
    np.testing.assert_array_equal(ExponentialMap.from_wxyz(quaternions), vectors)


@pytest.mark.parametrize(
    "kernel",
    [
        ExponentialMap.right_jacobians,
        ExponentialMap.inverse_right_jacobians,
        SkewSymmetricConverter.from_vectors,
    ],
)
def test_unsigned_integers_do_not_wrap_when_negated(
    kernel: Callable[[FloatArray], FloatArray],
) -> None:
    """
    Verify the kernels that negate their input on unsigned integers.

    Output: the result of the same values in float64.
    """
    expected = np.array([[1.0, 0.0, 2.0], [0.0, 1.0, 1.0]])
    vectors = cast(FloatArray, expected.astype(np.uint8))
    np.testing.assert_array_equal(kernel(vectors), kernel(expected))
