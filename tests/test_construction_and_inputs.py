"""Tests for trusted construction of derived rotations, indexing, input checks, and output layout."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import cast

import numpy as np
import pytest
from array_type import FloatArray
from scipy.spatial.transform import Rotation

from rotation import (
    BatchRotation,
    Quaternion,
    QuaternionFormat,
    Quaternions,
    RotationMatrices,
    RotationMatrix,
    RotationRepresentation,
    RotationVector,
    RotationVectors,
    SingleRotation,
)

CLASSES: list[type[RotationRepresentation]] = [
    RotationMatrix,
    RotationMatrices,
    RotationVector,
    RotationVectors,
    Quaternion,
    Quaternions,
]


@pytest.fixture
def validation_calls(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Record the class of every constructor validation that runs."""
    calls: list[str] = []
    for cls in CLASSES:
        original = cast(
            Callable[[RotationRepresentation], None], vars(cls)["__post_init__"]
        )

        def counting(
            self: RotationRepresentation,
            original: Callable[[RotationRepresentation], None] = original,
            name: str = cls.__name__,
        ) -> None:
            calls.append(name)
            original(self)

        monkeypatch.setattr(cls, "__post_init__", counting)
    yield calls


class TestTrustedConstruction:
    def test_derived_rotations_skip_validation(
        self, validation_calls: list[str]
    ) -> None:
        """
        Verify factories and operations on valid rotations never run the constructor's validation.

        Output: no recorded validation after the inputs are built.
        """
        generator = np.random.default_rng(0)
        matrices = RotationMatrices.random(5, generator)
        vectors = RotationVectors.random(5, generator)
        quaternions = Quaternions.random(5, generator, QuaternionFormat.XYZW)
        single = Quaternion.random(generator)
        sources = generator.standard_normal((4, 3))
        assert validation_calls == []
        derived: list[object] = [
            RotationMatrix.identity(),
            Quaternion.identity(QuaternionFormat.XYZW),
            RotationVectors.identity(3),
            RotationMatrices.from_rotation(quaternions),
            Quaternions.from_rotation(matrices, QuaternionFormat.XYZW),
            RotationVector.from_rotation(single),
            Quaternions.from_rotations(list(matrices)),
            matrices[1],
            matrices[1:3],
            list(vectors),
            quaternions[np.array([0, 2])],
            matrices @ vectors,
            single @ quaternions,
            vectors.inverse,
            quaternions**0.5,
            single.slerp(matrices[0], 0.3),
            matrices.mean(),
            quaternions.canonical(),
            quaternions.with_format(QuaternionFormat.WXYZ),
            RotationMatrix.align_vectors(sources, sources),
            Quaternions.between_vectors(sources, sources[::-1]),
            RotationMatrices.from_approximate_matrices(matrices.value),
        ]
        assert len(derived) == 22
        assert validation_calls == []
        _ = RotationMatrix(value=np.eye(3))
        assert validation_calls == ["RotationMatrix"]

    def test_views_are_shared_not_copied(self) -> None:
        """
        Verify slices, elements, and same-representation conversions reuse the stored array.

        Output: results that share memory with the source and stay read-only.
        """
        matrices = RotationMatrices.random(6, np.random.default_rng(1))
        for derived in (
            matrices[2:5],
            matrices[3],
            RotationMatrices.from_rotation(matrices),
        ):
            assert np.shares_memory(derived.value, matrices.value)
            assert not derived.value.flags.writeable

    def test_identity_returns_independent_arrays(self) -> None:
        """
        Verify each identity owns its array, so making one read-only freezes nothing shared.

        Output: distinct read-only arrays and a writeable fresh quaternion.
        """
        first = Quaternion.identity()
        second = Quaternion.identity()
        assert not np.shares_memory(first.value, second.value)
        assert not first.value.flags.writeable
        np.testing.assert_array_equal(first.value, [1.0, 0.0, 0.0, 0.0])


class TestIndexing:
    def test_sequences_and_arrays_of_indices_select_batches(self) -> None:
        """
        Verify lists, integer arrays, and masks select batches and integers select rotations.

        Output: batches of the selected length and a single rotation.
        """
        matrices = RotationMatrices.random(4, np.random.default_rng(2))
        assert isinstance(matrices[[0, 2]], RotationMatrices)
        assert len(matrices[[0, 2]]) == 2
        assert len(matrices[np.array([True, False, True, True])]) == 3
        assert isinstance(matrices[np.int64(1)], RotationMatrix)

    def test_partial_selections_are_rejected(self) -> None:
        """
        Verify an index that selects part of a rotation raises.

        Output: IndexError.
        """
        matrices = RotationMatrices.random(4, np.random.default_rng(3))
        with pytest.raises(IndexError, match="whole rotations"):
            _ = matrices[0, 1]


class TestInputChecks:
    def test_single_slerp_rejects_a_batch(self) -> None:
        """
        Verify a single rotation cannot interpolate towards a batch.

        Output: TypeError pointing to BatchRotation.slerp.
        """
        generator = np.random.default_rng(4)
        # A batch passed where the signature asks for a single rotation, as untyped code may.
        batch = cast(
            SingleRotation, cast(object, RotationMatrices.random(3, generator))
        )
        with pytest.raises(TypeError, match="BatchRotation.slerp"):
            _ = RotationMatrix.random(generator).slerp(batch, 0.5)

    @pytest.mark.parametrize("value", [np.inf, -np.inf, np.nan])
    def test_non_finite_fractions_and_exponents_are_rejected(
        self, value: float
    ) -> None:
        """
        Verify interpolation fractions and exponents must be finite.

        Output: ValueError naming the argument.
        """
        generator = np.random.default_rng(5)
        single = RotationVector.random(generator)
        batch = RotationVectors.random(2, generator)
        with pytest.raises(ValueError, match="fraction"):
            _ = single.slerp(single, value)
        with pytest.raises(ValueError, match="fractions"):
            _ = batch.slerp(single, [0.5, value])
        with pytest.raises(ValueError, match="exponent"):
            _ = single**value
        with pytest.raises(ValueError, match="exponent"):
            _ = batch**value

    @pytest.mark.parametrize("tolerance", [-1.0, np.inf, np.nan])
    def test_invalid_degeneracy_tolerances_are_rejected(self, tolerance: float) -> None:
        """
        Verify the degeneracy tolerance of vector alignment must be finite and non-negative.

        Output: ValueError naming the argument, for single and batched alignment.
        """
        pair = np.array([[1.0, 0.0, 0.0]])
        with pytest.raises(ValueError, match="degeneracy_tolerance"):
            _ = RotationMatrix.align_vectors(pair, pair, degeneracy_tolerance=tolerance)
        with pytest.raises(ValueError, match="degeneracy_tolerance"):
            _ = RotationMatrices.align_vectors(
                pair[np.newaxis], pair[np.newaxis], degeneracy_tolerance=tolerance
            )


class TestAlignmentScale:
    @pytest.mark.parametrize("scale", [1e-60, 1e-45, 1e-30, 1.0, 1e60, 1e100])
    def test_alignment_is_independent_of_the_scale_of_the_vectors(
        self, scale: float
    ) -> None:
        """
        Verify the rank decisions do not underflow or overflow for tiny or huge vectors.

        Output: the true rotation to rounding, for single and batched alignment.
        """
        generator = np.random.default_rng(6)
        sources = generator.standard_normal((6, 3)) * scale
        truth = RotationMatrix.random(generator)
        targets = truth.apply(sources)
        single = RotationMatrix.align_vectors(sources, targets)
        batch = RotationMatrices.align_vectors(sources[np.newaxis], targets[np.newaxis])
        assert single.angle_to(truth) < 1e-14
        assert batch[0].angle_to(truth) < 1e-14


class TestOutputLayout:
    @pytest.mark.parametrize("count", [1, 64, 1000])
    def test_conversions_are_c_contiguous(self, count: int) -> None:
        """
        Verify every array form and stored conversion is C-contiguous at every batch size.

        Output: C-contiguous arrays.
        """
        vectors = RotationVectors.random(count, np.random.default_rng(7))
        quaternions = Quaternions.from_rotation(vectors, QuaternionFormat.XYZW)
        for array in (
            vectors.wxyz,
            vectors.xyzw,
            vectors.rotation_matrix,
            quaternions.value,
            quaternions.rotation_vector,
            RotationMatrices.from_rotation(vectors).value,
        ):
            assert array.flags.c_contiguous

    def test_construction_stores_c_contiguous_copies(self) -> None:
        """
        Verify a Fortran-ordered input is stored C-contiguous.

        Output: a C-contiguous read-only copy.
        """
        value = np.asfortranarray(Rotation.random(5, random_state=8).as_rotvec())
        vectors = RotationVectors(value=value)
        assert vectors.value.flags.c_contiguous
        assert not vectors.value.flags.writeable

    def test_array_forms_are_cached(self) -> None:
        """
        Verify each array form is computed once and returned as the same read-only array.

        Output: identical objects on repeated access.
        """
        rotation: BatchRotation[SingleRotation] = Quaternions.random(
            3, np.random.default_rng(9), QuaternionFormat.XYZW
        )
        for name in ("rotation_matrix", "rotation_vector", "wxyz", "xyzw"):
            first = cast(FloatArray, getattr(rotation, name))
            assert getattr(rotation, name) is first
            assert not first.flags.writeable
