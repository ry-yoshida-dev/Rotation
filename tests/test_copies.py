"""Tests that copied and unpickled rotations stay equal and immutable."""

from __future__ import annotations

import copy
import pickle
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import numpy as np
import pytest

from rotation import (
    Quaternions,
    RotationMatrix,
    RotationRepresentation,
    RotationVectors,
)


@dataclass(frozen=True, eq=False)
class ScratchMatrix(RotationMatrix):
    scratch: np.ndarray


def pickled(rotation: RotationRepresentation) -> RotationRepresentation:
    """
    Pickle a rotation and load it again.

    Output: the loaded rotation.
    """
    return cast(RotationRepresentation, pickle.loads(pickle.dumps(rotation)))


@pytest.mark.parametrize("duplicate", [copy.copy, copy.deepcopy, pickled])
def test_copies_are_read_only(
    duplicate: Callable[[RotationRepresentation], RotationRepresentation],
) -> None:
    """
    Verify copies of rotations whose array forms were already cached.

    Output: the same type and values, stored and cached arrays read-only.
    """
    generator = np.random.default_rng(0)
    rotations: list[RotationRepresentation] = [
        RotationMatrix.random(generator),
        RotationVectors.random(3, generator),
        Quaternions.random(3, generator),
    ]
    for rotation in rotations:
        _ = rotation.rotation_matrix, rotation.wxyz
        duplicated = duplicate(rotation)
        assert type(duplicated) is type(rotation)
        np.testing.assert_array_equal(duplicated.value, rotation.value)
        for array in (
            duplicated.value,
            duplicated.rotation_matrix,
            duplicated.wxyz,
            duplicated.xyzw,
        ):
            assert not array.flags.writeable


def test_copies_keep_writable_fields_of_subclasses() -> None:
    """
    Verify a subclass whose own array field is meant to be modified.

    Output: the field stays writable in a deep copy, and the value read-only.
    """
    matrix = ScratchMatrix(value=np.eye(3), scratch=np.zeros(2))
    duplicated = copy.deepcopy(matrix)
    duplicated.scratch[0] = 1.0
    assert matrix.scratch[0] == 0.0
    assert not duplicated.value.flags.writeable
