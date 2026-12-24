"""Tests for vector alignment (Wahba's problem), including degenerate configurations."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rotation import Quaternion, QuaternionFormat, RotationMatrix, RotationVector


class TestAlignVectors:
    def test_agrees_with_scipy_on_noisy_data(self) -> None:
        """
        Verify the estimate reaches SciPy's optimum on noisy weighted data.

        Input: 50 vectors, their rotated images with noise, and random weights.
        Output: the same rotation as SciPy to 1e-12.
        """
        generator = np.random.default_rng(0)
        truth = RotationMatrix.random(generator)
        sources = generator.standard_normal((50, 3))
        targets = truth.apply(sources) + 0.01 * generator.standard_normal((50, 3))
        weights = generator.uniform(0.1, 2.0, 50)
        estimate = RotationMatrix.align_vectors(sources, targets, weights)
        reference, _ = Rotation.align_vectors(targets, sources, weights=weights)
        np.testing.assert_allclose(estimate.value, reference.as_matrix(), atol=1e-12)
        assert estimate.angle_to(truth) < 0.01

    def test_never_returns_a_reflection(self) -> None:
        """
        Verify mirrored targets still give a proper rotation.

        Input: targets reflected through the xy-plane.
        Output: determinant +1 and the best proper rotation, as SciPy finds it.
        """
        sources = np.random.default_rng(1).standard_normal((10, 3))
        targets = sources * [1.0, 1.0, -1.0]
        estimate = RotationMatrix.align_vectors(sources, targets)
        reference, _ = Rotation.align_vectors(targets, sources)
        assert np.linalg.det(estimate.value) == pytest.approx(1.0)
        assert estimate.is_close(RotationMatrix(value=reference.as_matrix()))

    def test_collinear_pairs_give_shortest_arc(self) -> None:
        """
        Verify the smallest optimal rotation when every pair is collinear.

        Input: three pairs along +X mapped along +Y, one with zero weight elsewhere.
        Output: 90° about +Z.
        """
        sources = [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        targets = [[0.0, 1.0, 0.0], [0.0, 2.0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]]
        estimate = RotationVector.align_vectors(sources, targets, [1.0, 1.0, 1.0, 0.0])
        np.testing.assert_allclose(estimate.value, [0.0, 0.0, np.pi / 2], atol=1e-12)

    def test_opposite_single_pair_gives_half_turn(self) -> None:
        """
        Verify one pair in opposite directions gives a half turn about a perpendicular axis.

        Output: a rotation by π mapping the source onto the target.
        """
        estimate = RotationMatrix.align_vectors([[1.0, 2.0, 3.0]], [[-1.0, -2.0, -3.0]])
        assert estimate.angle == pytest.approx(np.pi)
        np.testing.assert_allclose(estimate.apply([1.0, 2.0, 3.0]), [-1.0, -2.0, -3.0])

    def test_vanishing_correlation_gives_identity(self) -> None:
        """
        Verify that when every rotation is optimal, the identity is returned.

        Input: zero source vectors.
        Output: the identity.
        """
        estimate = RotationMatrix.align_vectors(np.zeros((2, 3)), np.eye(3)[:2])
        np.testing.assert_array_equal(estimate.value, np.eye(3))

    def test_quaternion_takes_format(self) -> None:
        """
        Verify the quaternion factory returns its result in the requested format.

        Output: a scalar-last quaternion of the true rotation.
        """
        generator = np.random.default_rng(2)
        truth = Quaternion.random(generator)
        sources = generator.standard_normal((5, 3))
        estimate = Quaternion.align_vectors(
            sources,
            truth.apply(sources),
            None,
            QuaternionFormat.XYZW,
        )
        assert estimate.format is QuaternionFormat.XYZW
        assert estimate.is_close(truth, atol=1e-12)

    def test_rejects_non_finite_vectors(self) -> None:
        """
        Verify non-finite input is rejected.

        Output: ValueError.
        """
        with pytest.raises(ValueError, match="finite"):
            _ = RotationMatrix.align_vectors([[np.nan, 0.0, 0.0]], [[1.0, 0.0, 0.0]])
