from enum import Enum


class ArrayForm(Enum):
    """
    Array form in which a rotation, or a batch of them, is handed to an arithmetic.

    Every representation computes each form once and caches it, so an arithmetic
    that names the form it works in converts nothing on repeated use.

    Attributes
    ----------
    ROTATION_MATRIX : ArrayForm
        Rotation matrices with shape (..., 3, 3).
    ROTATION_VECTOR : ArrayForm
        Rotation vectors with shape (..., 3); representations other than rotation
        vectors give lengths in [0, π].
    UNIT_WXYZ : ArrayForm
        Scalar-first quaternions with shape (..., 4), normalized up to rounding.
    """

    ROTATION_MATRIX = "rotation_matrix"
    ROTATION_VECTOR = "rotation_vector"
    UNIT_WXYZ = "unit_wxyz"
