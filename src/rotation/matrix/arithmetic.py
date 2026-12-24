from typing import ClassVar, cast, override

import numpy as np
from array_type import FloatArray

from ..algebra import ExponentialMap, SpecialOrthogonalMatrix, UnitQuaternion
from ..arithmetic import RotationArithmetic
from ..array_form import ArrayForm


class MatrixArithmetic(RotationArithmetic):
    """
    Arithmetic of rotation matrices: composition is the matrix product and the inverse the transpose.

    Both are exact up to the rounding of one product, with no round trip through
    another representation.
    """

    layout_form: ClassVar[ArrayForm] = ArrayForm.ROTATION_MATRIX
    composition_form: ClassVar[ArrayForm] = ArrayForm.ROTATION_MATRIX

    @override
    def to_rotation_matrices(self, values: FloatArray) -> FloatArray:
        return values

    @override
    def to_rotation_vectors(self, values: FloatArray) -> FloatArray:
        return ExponentialMap.from_matrices(values)

    @override
    def to_wxyz(self, values: FloatArray) -> FloatArray:
        return UnitQuaternion.from_matrices(values)

    @override
    def from_rotation_matrices(self, matrices: FloatArray) -> FloatArray:
        return matrices

    @override
    def from_rotation_vectors(self, vectors: FloatArray) -> FloatArray:
        return ExponentialMap.to_matrices(vectors)

    @override
    def from_wxyz(self, quaternions: FloatArray) -> FloatArray:
        return UnitQuaternion.to_matrices(quaternions)

    @override
    def compose(self, left: FloatArray, right: FloatArray) -> FloatArray:
        return cast(FloatArray, np.matmul(left, right))

    @override
    def relative_angles(self, left: FloatArray, right: FloatArray) -> FloatArray:
        relative = cast(
            FloatArray,
            np.matmul(np.swapaxes(left, -1, -2), right),
        )
        return SpecialOrthogonalMatrix.angles(relative)

    @override
    def inverse(self, values: FloatArray) -> FloatArray:
        return np.swapaxes(values, -1, -2)

    @override
    def angles(self, values: FloatArray) -> FloatArray:
        return SpecialOrthogonalMatrix.angles(values)
