"""Tests for RotationMatrix."""

from __future__ import annotations

import numpy as np
import pytest

from rotation import RotationMatrices, RotationMatrix


class TestRotationMatrixValidation:
    def test_converts_to_readonly_float64(
        self, rotation_z_90_matrix: np.ndarray
    ) -> None:
        """
        Verify single-precision input is stored as a read-only float64 array.

        Input: 90° Z rotation as float32.
        Output: stored float64 array that cannot be written.
        """
        rotation = RotationMatrix(value=rotation_z_90_matrix.astype(np.float32))
        assert rotation.value.dtype == np.float64
        assert not rotation.value.flags.writeable

    def test_rejects_invalid_shape(self) -> None:
        """
        Verify non-(3, 3) arrays are rejected.

        Input: 2×2 array.
        Output: ValueError.
        """
        with pytest.raises(ValueError, match="shape"):
            _ = RotationMatrix(value=np.eye(2))

    def test_rejects_non_orthogonal_matrix(self) -> None:
        """
        Verify non-orthogonal arrays are rejected.

        Input: shear matrix.
        Output: ValueError.
        """
        shear = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        with pytest.raises(ValueError, match="orthogonal"):
            _ = RotationMatrix(value=shear)

    def test_rejects_reflection(self) -> None:
        """
        Verify reflection matrices are rejected.

        Input: diagonal matrix with determinant -1.
        Output: ValueError.
        """
        with pytest.raises(ValueError, match="determinant"):
            _ = RotationMatrix(value=np.diag([1.0, 1.0, -1.0]))


class TestRotationMatrixFactories:
    def test_from_approximate_matrix_by_svd(
        self, rotation_z_90_matrix: np.ndarray
    ) -> None:
        """
        Verify SVD projection recovers a valid rotation close to the input.

        Input: noisy 90° Z rotation.
        Output: matrix close to the clean rotation.
        """
        noise = 1e-3 * np.random.default_rng(0).standard_normal((3, 3))
        fitted = RotationMatrix.from_approximate_matrix_by_svd(
            rotation_z_90_matrix + noise
        )
        np.testing.assert_allclose(fitted.value, rotation_z_90_matrix, atol=1e-2)

    def test_from_approximate_matrix_by_svd_fixes_reflection(self) -> None:
        """
        Verify SVD projection of a reflection returns a proper rotation.

        Input: reflection through the XY plane.
        Output: matrix with determinant +1.
        """
        fitted = RotationMatrix.from_approximate_matrix_by_svd(
            np.diag([1.0, 1.0, -1.0])
        )
        assert np.linalg.det(fitted.value) == pytest.approx(1.0)

    def test_from_approximate_matrix_by_qr_keeps_first_column(
        self, rotation_z_90_matrix: np.ndarray
    ) -> None:
        """
        Verify QR projection keeps the direction of the first column.

        Input: noisy 90° Z rotation.
        Output: first column parallel to the input's first column.
        """
        noisy = rotation_z_90_matrix + 1e-3 * np.random.default_rng(1).standard_normal(
            (3, 3)
        )
        fitted = RotationMatrix.from_approximate_matrix_by_qr(noisy)
        expected = noisy[:, 0] / np.linalg.norm(noisy[:, 0])
        np.testing.assert_allclose(fitted.x_axis, expected, atol=1e-12)

    def test_from_approximate_matrix_by_qr_rejects_dependent_columns(self) -> None:
        """
        Verify columns that are parallel up to rounding are not orthonormalized into an arbitrary rotation.

        Input: random first columns with multiples of them as second columns.
        Output: ValueError for each of them, alone and in a batch.
        """
        generator = np.random.default_rng(0)
        for factor in (1.0, -2.0, 3.3, 1e-7, 1e7):
            for _ in range(50):
                matrix = generator.standard_normal((3, 3))
                matrix[:, 1] = factor * matrix[:, 0]
                with pytest.raises(ValueError, match="linearly independent"):
                    _ = RotationMatrix.from_approximate_matrix_by_qr(matrix)
                with pytest.raises(ValueError, match="linearly independent"):
                    _ = RotationMatrices.from_approximate_matrices_by_qr(
                        np.stack([np.eye(3), matrix])
                    )

    @pytest.mark.filterwarnings("ignore:overflow")
    @pytest.mark.parametrize("scales", [(1e200, 1.0), (1.0, 1e200), (1e200, 1e200)])
    def test_from_approximate_matrix_by_qr_rejects_overflow(
        self, scales: tuple[float, float]
    ) -> None:
        """
        Verify columns whose squares overflow do not give a matrix with zero columns.

        Output: ValueError.
        """
        with pytest.raises(ValueError):
            _ = RotationMatrix.from_approximate_matrix_by_qr(np.diag([*scales, 1.0]))

    @pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3])
    def test_from_approximate_matrix_by_qr_ignores_scale(self, scale: float) -> None:
        """
        Verify the projection of a scaled rotation, and that nearly parallel columns still have one.

        Input: a rotation times ``scale``; columns 1e-12 radians apart.
        Output: the rotation; the rotation that keeps the plane of the columns.
        """
        truth = RotationMatrix.random(np.random.default_rng(2))
        fitted = RotationMatrix.from_approximate_matrix_by_qr(scale * truth.value)
        assert fitted.angle_to(truth) < 1e-15
        near = scale * np.array([[1.0, 1.0, 0.0], [0.0, 1e-12, 0.0], [0.0, 0.0, 1.0]])
        fitted = RotationMatrix.from_approximate_matrix_by_qr(near)
        np.testing.assert_allclose(fitted.value, np.eye(3), atol=1e-15)

    @pytest.mark.parametrize(
        "factory",
        [
            RotationMatrix.from_approximate_matrix_by_svd,
            RotationMatrix.from_approximate_matrix_by_qr,
        ],
    )
    def test_approximate_factories_reject_invalid_shape(self, factory: object) -> None:
        """
        Verify the projections reject non-(3, 3) input.

        Output: ValueError.
        """
        assert callable(factory)
        with pytest.raises(ValueError, match="shape"):
            _ = factory(np.eye(2))


class TestRotationMatrixAxes:
    def test_axes_match_columns(self, rotation_z_90_matrix: np.ndarray) -> None:
        """
        Verify axis accessors return the matrix columns.

        Input: 90° Z rotation.
        Output: x/y/z axes equal the respective columns.
        """
        rotation = RotationMatrix(value=rotation_z_90_matrix)
        np.testing.assert_allclose(rotation.x_axis, [0.0, 1.0, 0.0])
        np.testing.assert_allclose(rotation.y_axis, [-1.0, 0.0, 0.0])
        np.testing.assert_allclose(rotation.z_axis, [0.0, 0.0, 1.0])


class TestRotationMatrixConveniences:
    def test_unit_matrix_is_identity(self) -> None:
        """
        Verify unit_matrix returns the identity.

        Output: 3×3 identity.
        """
        np.testing.assert_array_equal(RotationMatrix.unit_matrix().value, np.eye(3))

    def test_transpose_is_inverse_matrix(
        self, rotation_z_90_matrix: np.ndarray
    ) -> None:
        """
        Verify T is the transpose, which equals the matrix of the inverse.

        Output: T equals inverse.value.
        """
        rotation = RotationMatrix(value=rotation_z_90_matrix)
        np.testing.assert_array_equal(rotation.T, rotation_z_90_matrix.T)
        np.testing.assert_allclose(rotation.T, rotation.inverse.value, atol=1e-12)

    def test_validity_flags(self, rotation_z_90_matrix: np.ndarray) -> None:
        """
        Verify the validity flags of a stored matrix.

        Output: True for both.
        """
        rotation = RotationMatrix(value=rotation_z_90_matrix)
        assert rotation.is_orthogonal
        assert rotation.is_determinant_correct

    def test_validate_rotation_matrix_array(self) -> None:
        """
        Verify the array validator accepts rotations and rejects reflections.

        Output: no error, then ValueError.
        """
        RotationMatrix.validate_rotation_matrix_array(np.eye(3))
        with pytest.raises(ValueError, match="determinant"):
            RotationMatrix.validate_rotation_matrix_array(np.diag([1.0, 1.0, -1.0]))
