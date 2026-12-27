"""Tests for shortest arcs and axes of directions that are nearly opposite, tiny, or huge."""

from __future__ import annotations

import numpy as np
import pytest
from array_type import FloatArray

from rotation import (
    Quaternion,
    QuaternionFormat,
    Quaternions,
    RotationMatrices,
    RotationMatrix,
    RotationVector,
    RotationVectors,
    ShortestArc,
    UnitQuaternionAlgebra,
)
from rotation.algebra.vector_products import matrix_vector_products

LENGTHS = [5e-324, 1e-310, 1e-200, 1e-9, 1.0, 1e200, 1e308]
"""Lengths whose squares underflow, are ordinary, or overflow."""


def unit(vectors: FloatArray) -> FloatArray:
    """
    Normalize ordinary-sized vectors along the last axis.

    Output: vectors of length 1.
    """
    norms: FloatArray = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / norms


@pytest.mark.parametrize("offset", [0.0, 1e-17, 1e-15, 1e-12, 1e-8, 1e-4, 1.0])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_shortest_arc_reaches_the_target_near_both_ends(
    offset: float, sign: float
) -> None:
    """
    Verify the arc between nearly opposite and nearly equal directions, alone and stacked.

    Output: targets reached within 1e-14 about an axis perpendicular to the source.
    """
    generator = np.random.default_rng(3)
    sources = unit(generator.standard_normal((200, 3)))
    targets = unit(sign * sources + offset * generator.standard_normal((200, 3)))
    stacked = ShortestArc.to_wxyz(sources, targets)
    single = np.stack(
        [
            ShortestArc.to_wxyz(sources[index, ...], targets[index, ...])
            for index in range(len(sources))
        ]
    )
    for quaternions in (stacked, single):
        reached = matrix_vector_products(
            UnitQuaternionAlgebra.to_matrices(quaternions), sources
        )
        np.testing.assert_allclose(reached, targets, rtol=0.0, atol=1e-14)
        tilts = np.sum(quaternions[:, 1:] * sources, axis=-1)
        np.testing.assert_allclose(tilts, 0.0, atol=1e-14)
        np.testing.assert_allclose(
            np.linalg.norm(quaternions, axis=-1), 1.0, rtol=0.0, atol=2e-15
        )


@pytest.mark.parametrize("source_length", LENGTHS)
@pytest.mark.parametrize("target_length", LENGTHS)
def test_between_vectors_ignores_lengths(
    source_length: float, target_length: float
) -> None:
    """
    Verify perpendicular directions of any length.

    Output: a quarter turn about +Z.
    """
    source, target = [source_length, 0.0, 0.0], [0.0, target_length, 0.0]
    single = RotationMatrix.between_vectors(source, target)
    batch = RotationMatrices.between_vectors([source] * 2, [target] * 2)
    expected = [0.0, 0.0, np.pi / 2.0]
    np.testing.assert_allclose(single.rotation_vector, expected, atol=1e-15)
    np.testing.assert_allclose(batch.rotation_vector, [expected] * 2, atol=1e-15)


@pytest.mark.parametrize("length", LENGTHS)
def test_any_non_zero_length_has_a_direction(length: float) -> None:
    """
    Verify axes and quaternion components of any non-zero length.

    Output: the direction, normalized.
    """
    axis = [0.0, length, 0.0]
    turn = RotationVector.from_axis_angle(axis, 0.5)
    np.testing.assert_allclose(turn.value, [0.0, 0.5, 0.0], rtol=1e-15)
    turns = RotationVectors.from_axes_angles([axis] * 2, [0.5, -0.5])
    np.testing.assert_allclose(turns.value[:, 1], [0.5, -0.5], rtol=1e-15)
    components = [0.0, 0.0, length, 0.0]
    wxyz = QuaternionFormat.WXYZ
    one = Quaternion.from_unnormalized_components(components, wxyz)
    np.testing.assert_allclose(one.value, [0.0, 0.0, 1.0, 0.0], rtol=1e-15)
    many = Quaternions.from_unnormalized_components([components] * 2, wxyz)
    np.testing.assert_allclose(many.value, [one.value] * 2, rtol=1e-15)


def test_axis_of_a_tiny_rotation_is_defined() -> None:
    """
    Verify the axis of a rotation by 1e-12 radians, which is not the identity.

    Output: the unit axis, alone and in a batch.
    """
    vector = np.array([0.0, 0.0, -1e-12])
    np.testing.assert_array_equal(RotationVector(value=vector).axis, [0.0, 0.0, -1.0])
    batch = RotationVectors(value=np.array([vector, 2.0 * vector]))
    np.testing.assert_array_equal(batch.axes, [[0.0, 0.0, -1.0]] * 2)


@pytest.mark.parametrize("entry", [0.0, np.nan, np.inf])
def test_vectors_without_a_direction_are_rejected(entry: float) -> None:
    """
    Verify zero and non-finite axes and quaternion components.

    Output: ValueError.
    """
    with pytest.raises(ValueError, match="rotation axis"):
        _ = RotationVector.from_axis_angle([entry, 0.0, 0.0], 1.0)
    with pytest.raises(ValueError, match="rotation axes"):
        _ = RotationVectors.from_axes_angles(
            [[1.0, 0.0, 0.0], [entry, 0.0, 0.0]], [1, 1]
        )
    with pytest.raises(ValueError, match="quaternion"):
        _ = Quaternion.from_unnormalized_components(
            [entry, 0.0, 0.0, 0.0], QuaternionFormat.XYZW
        )
