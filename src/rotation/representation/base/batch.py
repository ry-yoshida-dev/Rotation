from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from typing import ClassVar, Generic, Self, TypeVar, cast, overload

import numpy as np
import numpy.typing as npt
from array_type import BoolArray, FloatArray, IntegerArray

from ...algebra import NearestRotationSolver, ShortestArc
from ...estimation import (
    DEFAULT_CONVERGENCE_CRITERIA,
    ConvergenceCriteria,
    ResidualNorm,
    RotationDistance,
    VectorAligner,
)
from .input_validator import InputValidator
from .representation import RotationRepresentation
from .single import DEGENERACY_TOLERANCE, SingleRotation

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

    @classmethod
    def align_vectors(
        cls,
        sources: npt.ArrayLike,
        targets: npt.ArrayLike,
        weights: npt.ArrayLike | None = None,
        *,
        solver: NearestRotationSolver = NearestRotationSolver.SVD,
        degeneracy_tolerance: float = DEGENERACY_TOLERANCE,
    ) -> Self:
        """
        Estimate N rotations at once, each best mapping its ``sources`` onto its ``targets``.

        Each problem is solved as ``SingleRotation.align_vectors`` solves one,
        including the choice of the smallest optimal rotation for collinear pairs.

        Parameters
        ----------
        sources : array_like
            Vectors before the rotations, with shape (N, M, 3).
        targets : array_like
            Corresponding vectors after the rotations, with shape (N, M, 3).
        weights : array_like or None, default None
            Non-negative weights with shape (N, M), each row with a positive weight.
            ``None`` weighs every pair equally.
        solver : NearestRotationSolver, default NearestRotationSolver.SVD
            Decomposition that finds the optimal rotations: SVD is the
            Kabsch–Umeyama method and QUATERNION is Horn's.
        degeneracy_tolerance : float, default 1e-10
            Ratio of the second to the largest singular value of an attitude profile
            matrix below which its pairs count as collinear; finite and non-negative.

        Raises
        ------
        ValueError
            If ``sources`` and ``targets`` do not have the same shape (N, M, 3) with
            M >= 1 or are not finite, if ``weights`` does not have shape (N, M), is
            negative or non-finite, or has a row of zeros, or if
            ``degeneracy_tolerance`` is negative or not finite.
        """
        return cls._from_layout(
            cls._aligned_layout(sources, targets, weights, solver, degeneracy_tolerance)
        )

    @classmethod
    def between_vectors(cls, sources: npt.ArrayLike, targets: npt.ArrayLike) -> Self:
        """
        Create, for each pair, the smallest rotation that turns the source direction into the target direction.

        See ``SingleRotation.between_vectors`` for the choice of axis.

        Parameters
        ----------
        sources : array_like
            Directions before the rotations with shape (N, 3), of non-zero length.
        targets : array_like
            Directions after the rotations with shape (N, 3), of non-zero length.

        Raises
        ------
        ValueError
            If ``sources`` or ``targets`` does not have shape (N, 3), is not finite,
            or has a zero row, or if they have different lengths.
        """
        return cls._from_layout(cls._arc_layout(sources, targets))

    def mean(
        self,
        weights: npt.ArrayLike | None = None,
        distance: RotationDistance = RotationDistance.CHORDAL,
        norm: ResidualNorm = ResidualNorm.L2,
        criteria: ConvergenceCriteria = DEFAULT_CONVERGENCE_CRITERIA,
    ) -> _SingleRotationT:
        """
        Return the rotation minimizing the weighted ``norm`` of its ``distance`` to every rotation.

        The default, the chordal L2 mean, minimizes the weighted sum of squared
        Frobenius distances between rotation matrices in closed form. For rotations
        spread less than about 90° apart, it is close to the geodesic mean.

        Parameters
        ----------
        weights : array_like or None, default None
            Non-negative weight of each rotation with shape (N,). ``None`` weighs
            every rotation equally.
        distance : RotationDistance, default RotationDistance.CHORDAL
            Distance between the mean and each rotation.
        norm : ResidualNorm, default ResidualNorm.L2
            Norm of the distances: L2 for the mean, L1 for the median.
        criteria : ConvergenceCriteria, default ConvergenceCriteria()
            When an iterative estimate stops. The chordal L2 mean ignores it.

        Raises
        ------
        ValueError
            If the batch is empty, or if ``weights`` does not have shape (N,), is
            negative or non-finite, or is zero everywhere.
        """
        if len(self) == 0:
            raise ValueError("The mean of an empty batch is undefined.")
        weight_array = InputValidator.weights(weights, (len(self),))
        averager = distance.create_averager(norm, criteria)
        mean = averager.average(self._unit_wxyz, weight_array)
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

    def slerp(
        self,
        other: SingleRotation | BatchRotation[SingleRotation],
        fractions: npt.ArrayLike,
    ) -> Self:
        """
        Return the rotations a fraction of the way along the shortest geodesic from each rotation to ``other``.

        Each result is ``r ∘ (r⁻¹ ∘ o) ** f``; see ``SingleRotation.slerp``.

        Parameters
        ----------
        other : SingleRotation or BatchRotation
            One rotation, the end of every geodesic, or a batch of the same length,
            paired element by element.
        fractions : array_like
            One position for every geodesic, or one per rotation with shape (N,).

        Raises
        ------
        ValueError
            If ``other`` is a batch of a different length, or ``fractions`` is
            neither a scalar nor a shape (N,) array, or is not finite.
        """
        self._check_pairable(other)
        fraction_array = InputValidator.finite(fractions, "fractions")
        if fraction_array.shape not in ((), (len(self),)):
            raise ValueError(
                f"Invalid fractions: must be a scalar or a shape ({len(self)},) array, got shape {fraction_array.shape}."
            )
        return self._with_layout(self._interpolated_layout(other, fraction_array))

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
        # The shape alone does not tell a rotation from a column of three components.
        if selected.shape == element_shape and self._is_position(index):
            return self._single_with_value(selected)
        if (
            selected.ndim == self.value.ndim
            and selected.shape[1:] == element_shape
            and self._keeps_components(index)
        ):
            return self._with_value(selected)
        raise IndexError(
            f"Invalid index: must select whole rotations of shape {element_shape} along one axis, got shape {selected.shape}."
        )

    def __iter__(self) -> Iterator[_SingleRotationT]:
        """Iterate over the rotations one by one."""
        for index in range(len(self)):
            yield self._single_with_value(cast(FloatArray, self.value[index]))

    def _is_position(self, index: object) -> bool:
        """Return whether ``index``, which selects values of one rotation's shape, is the position of a rotation."""
        if isinstance(index, (int, np.integer)):
            return True
        if not isinstance(index, tuple):
            return np.ndim(cast(npt.ArrayLike, index)) == 0
        entries = cast(tuple[object, ...], index)
        position = cast(npt.ArrayLike, self._axis_entries(entries)[0])
        return np.ndim(position) == 0 and self._keeps_components(entries)

    def _keeps_components(self, index: object) -> bool:
        """Return whether ``index``, which selects as many components as a rotation has, keeps their order."""
        if not isinstance(index, tuple):
            return True
        for entry in self._axis_entries(cast(tuple[object, ...], index))[1:]:
            if not isinstance(entry, slice):
                return False
            step = cast("slice[object, object, int | None]", entry).step
            if step is not None and step < 0:
                return False
        return True

    def _axis_entries(self, index: tuple[object, ...]) -> list[object]:
        """Return what ``index`` selects along each axis of ``value``, the rotations first."""
        # A new axis, as in ``batch[0, None]``, moves no component.
        entries = [entry for entry in index if entry is not None]
        positions = [
            position for position, entry in enumerate(entries) if entry is Ellipsis
        ]
        if positions:
            # An ellipsis stands for whole axes, as in ``batch[..., 0, :]``.
            skipped = self.value.ndim - (len(entries) - 1)
            entries[positions[0] : positions[0] + 1] = [slice(None)] * skipped
        return entries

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

    @classmethod
    def _aligned_layout(
        cls,
        sources: npt.ArrayLike,
        targets: npt.ArrayLike,
        weights: npt.ArrayLike | None,
        solver: NearestRotationSolver,
        degeneracy_tolerance: float,
    ) -> FloatArray:
        source_array, target_array = InputValidator.correspondences(sources, targets, 3)
        weight_array = InputValidator.weights(weights, source_array.shape[:2])
        tolerance = InputValidator.tolerance(
            degeneracy_tolerance, "degeneracy_tolerance"
        )
        matrices = VectorAligner.solve(
            source_array, target_array, weight_array, solver, tolerance
        )
        return cls._arithmetic.from_rotation_matrices(matrices)

    @classmethod
    def _arc_layout(cls, sources: npt.ArrayLike, targets: npt.ArrayLike) -> FloatArray:
        source_array, target_array = InputValidator.directions(sources, targets, 2)
        quaternions = ShortestArc.to_wxyz(source_array, target_array)
        return cls._arithmetic.from_wxyz(quaternions)

    @staticmethod
    def _check_count(count: int) -> None:
        if count < 0:
            raise ValueError(f"Invalid count: must be non-negative, got {count}.")
