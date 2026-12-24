from abc import ABC, abstractmethod
from typing import ClassVar

from array_type import FloatArray

from .array_form import ArrayForm


class RotationArithmetic(ABC):
    """
    Closed-form arithmetic of one representation's arrays, shared by its single and batch classes.

    Every method takes and returns arrays: stacks in the representation's canonical
    layout, (..., 3, 3) matrices, (..., 3) rotation vectors, or (..., 4) scalar-first
    quaternions, or in the array form a method names. Stacks broadcast against each
    other like NumPy, so a single rotation combines with a batch without copies.
    """

    layout_form: ClassVar[ArrayForm]
    """Array form that equals the canonical layout, from which conversions start."""

    composition_form: ClassVar[ArrayForm]
    """Array form in which ``compose`` and ``relative_angles`` take their operands."""

    @abstractmethod
    def to_rotation_matrices(self, values: FloatArray) -> FloatArray:
        """
        Return the rotation matrices of ``values`` with shape (..., 3, 3).

        Parameters
        ----------
        values : FloatArray
            Rotations in this layout.
        """

    @abstractmethod
    def to_rotation_vectors(self, values: FloatArray) -> FloatArray:
        """
        Return the rotation vectors of ``values`` with shape (..., 3).

        Parameters
        ----------
        values : FloatArray
            Rotations in this layout.
        """

    @abstractmethod
    def to_wxyz(self, values: FloatArray) -> FloatArray:
        """
        Return scalar-first quaternions of ``values`` with shape (..., 4).

        Parameters
        ----------
        values : FloatArray
            Rotations in this layout.
        """

    @abstractmethod
    def from_rotation_matrices(self, matrices: FloatArray) -> FloatArray:
        """
        Return rotation matrices in this layout.

        Parameters
        ----------
        matrices : FloatArray
            Rotation matrices with shape (..., 3, 3).
        """

    @abstractmethod
    def from_rotation_vectors(self, vectors: FloatArray) -> FloatArray:
        """
        Return rotation vectors in this layout.

        Parameters
        ----------
        vectors : FloatArray
            Rotation vectors with shape (..., 3), of any length.
        """

    @abstractmethod
    def from_wxyz(self, quaternions: FloatArray) -> FloatArray:
        """
        Return scalar-first unit quaternions in this layout.

        Parameters
        ----------
        quaternions : FloatArray
            Unit quaternions with shape (..., 4).
        """

    @abstractmethod
    def compose(self, left: FloatArray, right: FloatArray) -> FloatArray:
        """
        Return, in this layout, the rotations that apply ``right`` first and then ``left``.

        Parameters
        ----------
        left : FloatArray
            Rotations applied second, in ``composition_form``.
        right : FloatArray
            Rotations applied first, in ``composition_form``, broadcast against
            ``left``.
        """

    @abstractmethod
    def relative_angles(self, left: FloatArray, right: FloatArray) -> FloatArray:
        """
        Return the angle in radians, in [0, π], of the rotation from each ``left`` to ``right``.

        Parameters
        ----------
        left : FloatArray
            Rotations to measure from, in ``composition_form``.
        right : FloatArray
            Rotations to measure to, in ``composition_form``, broadcast against
            ``left``.
        """

    @abstractmethod
    def inverse(self, values: FloatArray) -> FloatArray:
        """
        Return the inverse rotations.

        Parameters
        ----------
        values : FloatArray
            Rotations in this layout.
        """

    @abstractmethod
    def angles(self, values: FloatArray) -> FloatArray:
        """
        Return the rotation angles in radians with shape (...).

        Parameters
        ----------
        values : FloatArray
            Rotations in this layout.
        """
