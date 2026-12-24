from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from typing import ClassVar, Generic, Self, TypeVar, cast, overload

import numpy as np
import numpy.typing as npt
from array_type import BoolArray, FloatArray, IntegerArray

from .estimation import ChordalL2RotationAverager
from .representation import RotationRepresentation
from .single import SingleRotation
from .validation import InputValidation

_SingleRotationT = TypeVar("_SingleRotationT", bound=SingleRotation, covariant=True)


class BatchRotation(RotationRepresentation, ABC, Generic[_SingleRotationT]):
    """
    N rotations in one representation, processed together.

    Every operation is vectorized over the batch. Composing with ``@`` or comparing
    with a single rotation broadcasts it over the batch; two batches must have the
    same length and are paired element by element. Indexing with an integer returns
    the single rotation, and indexing with a slice or an array returns a batch.
    """

    _is_batch: ClassVar[bool] = True

    @abstractmethod
    def _single_with_value(self, value: FloatArray) -> _SingleRotationT:
        """Create one element like this batch's, such as with the same format, storing ``value``."""

    @classmethod
    def from_rotation(cls, rotations: BatchRotation[SingleRotation]) -> Self:
        """
        Convert a batch from any representation into this one.

        Parameters
        ----------
        rotations : BatchRotation
            Rotations to convert.
        """
        return cls._from_layout(cls._converted_layout(rotations))

    @classmethod
    def from_rotations(cls, rotations: Sequence[SingleRotation]) -> Self:
        """
        Gather single rotations in any representations into a batch.

        Parameters
        ----------
        rotations : Sequence[SingleRotation]
            Rotations to gather, possibly empty.
        """
        return cls._from_layout(cls._gathered_layout(rotations))

    @classmethod
    def identity(cls, count: int) -> Self:
        """
        Create ``count`` identity rotations.

        Parameters
        ----------
        count : int
            Number of rotations.

        Raises
        ------
        ValueError
            If ``count`` is negative.
        """
        return cls._from_layout(cls._identity_layout(count))

    @classmethod
    def random(cls, count: int, generator: np.random.Generator) -> Self:
        """
        Draw ``count`` rotations independently and uniformly at random from SO(3).

        Parameters
        ----------
        count : int
            Number of rotations.
        generator : numpy.random.Generator
            Source of randomness, such as ``np.random.default_rng(seed)``.

        Raises
        ------
        ValueError
            If ``count`` is negative.
        """
        return cls._from_layout(cls._random_layout(count, generator))

    def mean(
        self,
        weights: npt.ArrayLike | None = None,
    ) -> _SingleRotationT:
        """
        Return the mean rotation, which minimizes the weighted sum of squared chordal distances.

        The chordal distance is the Frobenius distance between rotation matrices, and
        the mean is computed in closed form. For rotations spread less than about 90°
        apart, it is close to the geodesic mean.

        Parameters
        ----------
        weights : array_like or None, default None
            Non-negative weight of each rotation with shape (N,). ``None`` weighs
            every rotation equally.

        Raises
        ------
        ValueError
            If the batch is empty, or if ``weights`` does not have shape (N,), is
            negative or non-finite, or is zero everywhere.
        """
        if len(self) == 0:
            raise ValueError("The mean of an empty batch is undefined.")
        weight_array = InputValidation.weights(weights, (len(self),))
        mean = ChordalL2RotationAverager().average(self._unit_wxyz, weight_array)
        layout = self._arithmetic.from_wxyz(mean)
        return self._single_with_value(self._value_from_layout(layout))

    @property
    def angles(self) -> FloatArray:
        """
        Return the rotation angle of each rotation in radians, in [0, π], with shape (N,).

        ``RotationVectors`` returns its stored lengths instead, which may exceed π.
        """
        return self._angles

    def angles_to(
        self, other: SingleRotation | BatchRotation[SingleRotation]
    ) -> FloatArray:
        """
        Return the angle in radians, in [0, π], from each rotation to ``other``.

        Parameters
        ----------
        other : SingleRotation or BatchRotation
            One rotation, compared with every rotation, or a batch of the same length,
            compared element by element.

        Returns
        -------
        FloatArray
            Geodesic distances with shape (N,).

        Raises
        ------
        ValueError
            If ``other`` is a batch of a different length.
        """
        self._check_pairable(other)
        return self._relative_angles(other)

    def is_close(
        self,
        other: SingleRotation | BatchRotation[SingleRotation],
        *,
        atol: float = 1e-6,
    ) -> BoolArray:
        """
        Return whether each rotation equals ``other`` within an angle of ``atol`` radians.

        Parameters
        ----------
        other : SingleRotation or BatchRotation
            One rotation, compared with every rotation, or a batch of the same length,
            compared element by element.
        atol : float, default 1e-6
            Largest angle in radians between the rotations that counts as close.

        Returns
        -------
        BoolArray
            Comparison results with shape (N,).

        Raises
        ------
        ValueError
            If ``other`` is a batch of a different length.
        """
        return self.angles_to(other) <= atol

    def __matmul__(self, other: SingleRotation | BatchRotation[SingleRotation]) -> Self:
        """
        Return the compositions that apply ``other`` first and then each rotation.

        Raises
        ------
        ValueError
            If ``other`` is a batch of a different length.
        """
        self._check_pairable(other)
        return self._with_layout(self._composed_layout(self, other))

    def __rmatmul__(self, other: SingleRotation) -> Self:
        """Return the compositions that apply each rotation first and then ``other``."""
        return self._with_layout(self._composed_layout(other, self))

    def __len__(self) -> int:
        """Return the number of rotations."""
        return len(self.value)

    @overload
    def __getitem__(self, index: int | np.integer) -> _SingleRotationT: ...

    @overload
    def __getitem__(
        self, index: slice | Sequence[int] | IntegerArray | BoolArray
    ) -> Self: ...

    def __getitem__(
        self, index: int | np.integer | slice | Sequence[int] | IntegerArray | BoolArray
    ) -> _SingleRotationT | Self:
        """
        Return one rotation for an integer, and a batch for a slice, a sequence of integers, or an array.

        Raises
        ------
        IndexError
            If ``index`` selects anything other than whole rotations.
        """
        selected: FloatArray = self.value[index]
        element_shape = self.value.shape[1:]
        if selected.shape[1:] == element_shape and selected.ndim == self.value.ndim:
            return self._with_value(selected)
        if selected.shape == element_shape:
            return self._single_with_value(selected)
        raise IndexError(
            f"Invalid index: must select whole rotations of shape {element_shape}, got shape {selected.shape}."
        )

    def __iter__(self) -> Iterator[_SingleRotationT]:
        """Iterate over the rotations one by one."""
        for index in range(len(self)):
            yield self._single_with_value(cast(FloatArray, self.value[index]))

    def _check_pairable(
        self, other: SingleRotation | BatchRotation[SingleRotation]
    ) -> None:
        if isinstance(other, BatchRotation) and len(other) != len(self):
            raise ValueError(
                f"Invalid batch: must have {len(self)} rotations to pair with, got {len(other)}."
            )

    @classmethod
    def _gathered_layout(cls, rotations: Sequence[SingleRotation]) -> FloatArray:
        if len(rotations) == 0:
            return cls._identity_layout(0)
        return np.stack([cls._converted_layout(rotation) for rotation in rotations])

    @classmethod
    def _identity_layout(cls, count: int) -> FloatArray:
        cls._check_count(count)
        quaternions = np.zeros((count, 4))
        quaternions[:, 0] = 1.0
        return cls._arithmetic.from_wxyz(quaternions)

    @classmethod
    def _random_layout(cls, count: int, generator: np.random.Generator) -> FloatArray:
        cls._check_count(count)
        return cls._arithmetic.from_wxyz(cls._random_wxyz(generator, (count,)))

    @staticmethod
    def _check_count(count: int) -> None:
        if count < 0:
            raise ValueError(f"Invalid count: must be non-negative, got {count}.")
