"""Tests against SciPy's rotations, an independent implementation, at every angle regime."""

from __future__ import annotations

import numpy as np
import pytest
from array_type import FloatArray
from scipy.linalg import expm
from scipy.spatial.transform import Rotation as ScipyRotation

from rotation import (
    BatchRotation,
    ExponentialMap,
    QuaternionFormat,
    Quaternions,
    RotationMatrices,
    RotationVectors,
    SingleRotation,
    SkewSymmetricConverter,
)

COUNT = 300
REPRESENTATIONS: list[type[BatchRotation[SingleRotation]]] = [
    RotationMatrices,
    RotationVectors,
    Quaternions,
]


def vectors_of_angles(angles: FloatArray) -> FloatArray:
    """
    Draw random axes and scale them by ``angles``.

    Output: rotation vectors with shape (N, 3).
    """
    axes = np.random.default_rng(11).standard_normal((len(angles), 3))
    norms: FloatArray = np.linalg.norm(axes, axis=1)
    return axes * (angles / norms)[:, np.newaxis]


@pytest.mark.parametrize(
    "angles",
    [
        np.zeros(COUNT),
        np.geomspace(1e-300, 1e-3, COUNT),
        np.linspace(0.0, 3.0, COUNT),
        np.pi - np.geomspace(1e-16, 1e-1, COUNT),
        np.full(COUNT, np.pi),
        np.linspace(3.2, 12.0, COUNT),
    ],
    ids=["zero", "tiny", "middle", "near_pi", "pi", "beyond_pi"],
)
def test_conversions_match_scipy(angles: FloatArray) -> None:
    """
    Verify matrices, quaternions, angles, and the round trip through all three representations.

    Output: SciPy's values within 1e-14, and the starting rotations back.
    """
    vectors = RotationVectors(value=vectors_of_angles(angles))
    reference = ScipyRotation.from_rotvec(vectors.value)
    matrices = RotationMatrices.from_rotation(vectors)
    np.testing.assert_allclose(matrices.value, reference.as_matrix(), atol=1e-14)
    quaternions = Quaternions.from_rotation(matrices, format=QuaternionFormat.XYZW)
    expected = reference.as_quat()
    signs = np.sign(np.sum(expected * quaternions.value, axis=1, keepdims=True))
    np.testing.assert_allclose(signs * quaternions.value, expected, atol=1e-14)
    np.testing.assert_allclose(quaternions.angles, reference.magnitude(), atol=1e-14)
    back = RotationVectors.from_rotation(quaternions)
    np.testing.assert_allclose(back.angles_to(vectors), 0.0, atol=1e-14)
    assert np.all(back.angles <= np.pi * (1.0 + 1e-15))


@pytest.mark.parametrize("representation", REPRESENTATIONS)
def test_operations_match_scipy(
    representation: type[BatchRotation[SingleRotation]],
) -> None:
    """
    Verify composition order, inverse, application, relative angles, interpolation, and the mean.

    Output: SciPy's values within 1e-13.
    """
    generator = np.random.default_rng(12)
    left = representation.random(COUNT, generator)
    right = Quaternions.random(COUNT, generator)
    left_reference = ScipyRotation.from_matrix(left.rotation_matrix)
    right_reference = ScipyRotation.from_matrix(right.rotation_matrix)
    relative = left_reference.inv() * right_reference
    points = generator.standard_normal((COUNT, 3))
    steps = ScipyRotation.from_rotvec(0.3 * relative.as_rotvec())
    pairs = [
        (
            (left @ right).rotation_matrix,
            (left_reference * right_reference).as_matrix(),
        ),
        (left.inverse.rotation_matrix, left_reference.inv().as_matrix()),
        (left.apply(points), left_reference.apply(points)),
        (left.angles_to(right), relative.magnitude()),
        (
            left.slerp(right, 0.3).rotation_matrix,
            (left_reference * steps).as_matrix(),
        ),
        (
            left[:20].mean().rotation_matrix,
            left_reference[:20].mean().as_matrix(),
        ),
    ]
    for actual, expected in pairs:
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-13)


@pytest.mark.parametrize("angle", [0.0, 1e-5, 0.99, 1.01, 1.99, 2.01, np.pi, 5.0, 7.0])
def test_left_jacobian_matches_the_matrix_exponential(angle: float) -> None:
    """
    Verify the left Jacobian, the integral of ``exp(s [ω]×)``, on both sides of the series limits.

    Output: the off-diagonal block of the exponential of the augmented matrix.
    """
    vector = vectors_of_angles(np.array([angle]))[0, ...]
    augmented = np.zeros((6, 6))
    augmented[:3, :3] = SkewSymmetricConverter.from_vectors(vector)
    augmented[:3, 3:] = np.eye(3)
    expected = expm(augmented)[:3, 3:]
    jacobian = ExponentialMap.left_jacobians(vector)
    np.testing.assert_allclose(jacobian, expected, atol=1e-14)
    inverse = ExponentialMap.inverse_left_jacobians(vector)
    np.testing.assert_allclose(inverse @ jacobian, np.eye(3), atol=1e-13)
