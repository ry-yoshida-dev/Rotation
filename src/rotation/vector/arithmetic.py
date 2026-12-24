from typing import ClassVar, override

from array_type import FloatArray

from ..algebra import ExponentialMap, UnitQuaternion
from ..arithmetic import RotationArithmetic
from ..array_form import ArrayForm


class RotationVectorArithmetic(RotationArithmetic):
    """
    Arithmetic of rotation vectors.

    Results are reduced to lengths in [0, π]: vectors already in range pass through
    bit for bit, and composition goes through quaternions, the cheapest exact route.
    Angles are the stored lengths, which may exceed π.
    """

    layout_form: ClassVar[ArrayForm] = ArrayForm.ROTATION_VECTOR
    composition_form: ClassVar[ArrayForm] = ArrayForm.UNIT_WXYZ

    @override
    def to_rotation_matrices(self, values: FloatArray) -> FloatArray:
        return ExponentialMap.to_matrices(values)

    @override
    def to_rotation_vectors(self, values: FloatArray) -> FloatArray:
        return values

    @override
    def to_wxyz(self, values: FloatArray) -> FloatArray:
        return ExponentialMap.to_wxyz(values)

    @override
    def from_rotation_matrices(self, matrices: FloatArray) -> FloatArray:
        return ExponentialMap.from_matrices(matrices)

    @override
    def from_rotation_vectors(self, vectors: FloatArray) -> FloatArray:
        return ExponentialMap.reduce(vectors)

    @override
    def from_wxyz(self, quaternions: FloatArray) -> FloatArray:
        return ExponentialMap.from_wxyz(quaternions)

    @override
    def compose(self, left: FloatArray, right: FloatArray) -> FloatArray:
        return ExponentialMap.from_wxyz(UnitQuaternion.multiply(left, right))

    @override
    def relative_angles(self, left: FloatArray, right: FloatArray) -> FloatArray:
        return UnitQuaternion.angles(UnitQuaternion.relative(left, right))

    @override
    def inverse(self, values: FloatArray) -> FloatArray:
        return -ExponentialMap.reduce(values)

    @override
    def angles(self, values: FloatArray) -> FloatArray:
        return ExponentialMap.angles(values)
