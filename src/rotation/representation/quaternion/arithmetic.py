from typing import ClassVar, override

from array_type import FloatArray

from ...algebra import ExponentialMap, UnitQuaternionAlgebra
from ..base import ArrayForm, RotationArithmetic


class QuaternionArithmetic(RotationArithmetic):
    """
    Arithmetic of scalar-first unit quaternions: composition is the Hamilton product, renormalized.

    The inverse is the conjugate, which keeps the sign of the scalar part.
    """

    layout_form: ClassVar[ArrayForm] = ArrayForm.UNIT_WXYZ
    composition_form: ClassVar[ArrayForm] = ArrayForm.UNIT_WXYZ

    @override
    def to_rotation_matrices(self, values: FloatArray) -> FloatArray:
        return UnitQuaternionAlgebra.to_matrices(values)

    @override
    def to_rotation_vectors(self, values: FloatArray) -> FloatArray:
        return ExponentialMap.from_wxyz(values)

    @override
    def to_wxyz(self, values: FloatArray) -> FloatArray:
        return values

    @override
    def from_rotation_matrices(self, matrices: FloatArray) -> FloatArray:
        return UnitQuaternionAlgebra.from_matrices(matrices)

    @override
    def from_rotation_vectors(self, vectors: FloatArray) -> FloatArray:
        return ExponentialMap.to_wxyz(vectors)

    @override
    def from_wxyz(self, quaternions: FloatArray) -> FloatArray:
        return quaternions

    @override
    def compose(self, left: FloatArray, right: FloatArray) -> FloatArray:
        return UnitQuaternionAlgebra.normalize(
            UnitQuaternionAlgebra.multiply(left, right)
        )

    @override
    def relative_angles(self, left: FloatArray, right: FloatArray) -> FloatArray:
        return UnitQuaternionAlgebra.angles(UnitQuaternionAlgebra.relative(left, right))

    @override
    def inverse(self, values: FloatArray) -> FloatArray:
        return UnitQuaternionAlgebra.conjugate(values)

    @override
    def angles(self, values: FloatArray) -> FloatArray:
        return UnitQuaternionAlgebra.angles(values)
