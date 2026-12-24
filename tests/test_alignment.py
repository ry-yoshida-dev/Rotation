"""Tests for vector alignment (Wahba's problem) and the shortest arc between directions."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rotation import (
    NearestRotationSolver,
    Quaternion,
    QuaternionFormat,
    Quaternions,
    RotationMatrices,
    RotationMatrix,
    RotationVector,
    RotationVectors,
)

SOLVERS = list(NearestRotationSolver)


class TestAlignVectors:
    @pytest.mark.parametrize("solver", SOLVERS)
    def test_methods_agree_with_scipy_on_noisy_data(
        self, solver: NearestRotationSolver
    ) -> None:
        """
        Verify both decompositions reach SciPy's optimum on noisy weighted data.

        Input: 50 vectors, their rotated images with noise, and random weights.
        Output: the same rotation as SciPy to 1e-12.
        """
        generator = np.random.default_rng(0)
        truth = RotationMatrix.random(generator)
        sources = generator.standard_normal((50, 3))
        targets = truth.apply(sources) + 0.01 * generator.standard_normal((50, 3))
        weights = generator.uniform(0.1, 2.0, 50)
        estimate = RotationMatrix.align_vectors(
            sources, targets, weights, solver=solver
        )
        reference, _ = Rotation.align_vectors(targets, sources, weights=weights)
        np.testing.assert_allclose(estimate.value, reference.as_matrix(), atol=1e-12)
        assert estimate.angle_to(truth) < 0.01

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_never_returns_a_reflection(self, solver: NearestRotationSolver) -> None:
        """
        Verify mirrored targets still give a proper rotation.

        Input: targets reflected through the xy-plane.
        Output: determinant +1 and the best proper rotation, as SciPy finds it.
        """
        sources = np.random.default_rng(1).standard_normal((10, 3))
        targets = sources * [1.0, 1.0, -1.0]
        estimate = RotationMatrix.align_vectors(sources, targets, solver=solver)
        reference, _ = Rotation.align_vectors(targets, sources)
        assert np.linalg.det(estimate.value) == pytest.approx(1.0)
        assert estimate.is_close(RotationMatrix(value=reference.as_matrix()))

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_collinear_pairs_give_shortest_arc(
        self, solver: NearestRotationSolver
    ) -> None:
        """
        Verify the smallest optimal rotation when every pair is collinear.

        Input: three pairs along +X mapped along +Y, one with zero weight elsewhere.
        Output: 90° about +Z.
        """
        sources = [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        targets = [[0.0, 1.0, 0.0], [0.0, 2.0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]]
        estimate = RotationVector.align_vectors(
            sources, targets, [1.0, 1.0, 1.0, 0.0], solver=solver
        )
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

    def test_quaternion_takes_format_and_solver(self) -> None:
        """
        Verify the quaternion factory keeps its format argument before the keywords.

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
            solver=NearestRotationSolver.QUATERNION,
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


class TestBatchAlignVectors:
    @pytest.mark.parametrize("solver", SOLVERS)
    def test_matches_single_problems(self, solver: NearestRotationSolver) -> None:
        """
        Verify a batch of problems equals solving each problem alone.

        Input: four problems, one of them a single collinear configuration.
        Output: the single solutions to 1e-14.
        """
        generator = np.random.default_rng(3)
        sources = generator.standard_normal((4, 6, 3))
        targets = generator.standard_normal((4, 6, 3))
        sources[3] = np.outer(generator.standard_normal(6), [1.0, 2.0, 2.0])
        targets[3] = np.outer(generator.standard_normal(6), [0.0, 0.0, 1.0])
        weights = generator.uniform(0.0, 1.0, (4, 6))
        batch = RotationMatrices.align_vectors(sources, targets, weights, solver=solver)
        for index in range(4):
            single = RotationMatrix.align_vectors(
                sources[index, ...],
                targets[index, ...],
                weights[index, ...],
                solver=solver,
            )
            np.testing.assert_allclose(
                batch.value[index, ...], single.value, atol=1e-14
            )

    def test_quaternions_keep_format(self) -> None:
        """
        Verify the quaternion batch factory takes a format.

        Output: scalar-last quaternions of the identity.
        """
        sources = np.random.default_rng(4).standard_normal((2, 3, 3))
        estimates = Quaternions.align_vectors(
            sources, sources, None, QuaternionFormat.XYZW
        )
        assert estimates.format is QuaternionFormat.XYZW
        assert np.all(estimates.is_close(Quaternion.identity()))

    def test_rejects_row_without_weight(self) -> None:
        """
        Verify each problem needs a positive weight.

        Output: ValueError.
        """
        with pytest.raises(ValueError, match="weights"):
            _ = RotationVectors.align_vectors(
                np.ones((2, 2, 3)), np.ones((2, 2, 3)), [[1.0, 0.0], [0.0, 0.0]]
            )


class TestBetweenVectors:
    @pytest.mark.parametrize(
        ("source", "target"),
        [
            ([1.0, 0.0, 0.0], [0.0, 3.0, 0.0]),
            ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0000001]),
            ([1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]),
            ([0.0, 0.0, 1.0], [0.0, 1e-12, -1.0]),
            ([2.0, -1.0, 0.5], [-0.3, 0.4, 1.0]),
        ],
    )
    def test_turns_source_onto_target_by_the_angle_between(
        self, source: list[float], target: list[float]
    ) -> None:
        """
        Verify the rotation maps the source direction onto the target direction by the smallest angle.

        Output: the rotated unit source equals the unit target, and the angle equals
        the angle between the vectors.
        """
        rotation = Quaternion.between_vectors(source, target)
        unit_source = np.asarray(source) / np.linalg.norm(source)
        unit_target = np.asarray(target) / np.linalg.norm(target)
        np.testing.assert_allclose(rotation.apply(unit_source), unit_target, atol=1e-12)
        between = np.arctan2(
            np.linalg.norm(np.cross(unit_source, unit_target)),
            unit_source @ unit_target,
        )
        assert rotation.angle == pytest.approx(between, abs=1e-12)

    def test_batch_matches_single(self) -> None:
        """
        Verify the batch factory pairs rows.

        Output: the single results.
        """
        generator = np.random.default_rng(5)
        sources = generator.standard_normal((5, 3))
        targets = generator.standard_normal((5, 3))
        batch = RotationMatrices.between_vectors(sources, targets)
        for index in range(5):
            single = RotationMatrix.between_vectors(
                sources[index, ...], targets[index, ...]
            )
            np.testing.assert_allclose(
                batch.value[index, ...], single.value, atol=1e-15
            )

    def test_rejects_zero_vector(self) -> None:
        """
        Verify a zero direction is rejected.

        Output: ValueError.
        """
        with pytest.raises(ValueError, match="non-zero"):
            _ = RotationVector.between_vectors([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
