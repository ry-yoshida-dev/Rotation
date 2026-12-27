from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import ClassVar, Self, override

import numpy as np
import numpy.typing as npt
from array_type import FloatArray

from ..algebra import NearestRotationSolver, UnitQuaternion
from ..arithmetic import RotationArithmetic
from ..batch import BatchRotation
from ..readonly_array import as_readonly, to_readonly_array
from ..single import DEGENERACY_TOLERANCE, SingleRotation
from ..vector_products import vector_norms
from .arithmetic import QuaternionArithmetic
from .format import QuaternionFormat
from .single import NORM_TOLERANCE, Quaternion

_UNIT_TOLERANCE = 8.0 * float(np.finfo(np.float64).eps)
"""Deviation of norms from 1 within which quaternions count as normalized up to rounding."""


@dataclass(frozen=True, eq=False)
class Quaternions(BatchRotation[Quaternion]):
    """
    N rotations stored as unit quaternions ``w + xi + yj + zk``.

    ``value`` keeps the component order given by ``format``, and operations,
    indexing, and the mean keep the format. Composition with ``@`` is the Hamilton
    product of each pair; use ``canonical`` for a unique sign per rotation.

    Parameters
    ----------
    value : FloatArray
        Quaternion components with shape (N, 4), ordered by ``format``.
    format : QuaternionFormat
        Order of the components.

    Raises
    ------
    ValueError
        If ``value`` does not have shape (N, 4) or a quaternion is not normalized
        within an absolute tolerance of 1e-6.
    """

    value: FloatArray
    format: QuaternionFormat

    _arithmetic: ClassVar[RotationArithmetic] = QuaternionArithmetic()

    def __post_init__(self) -> None:
        """Validate the quaternions and store a read-only float64 copy of them."""
        components = Quaternions._as_components(self.value)
        norms = vector_norms(components)
        deviations: FloatArray = np.abs(norms - 1.0)
        deviation = float(np.max(deviations)) if len(deviations) else 0.0
        if not deviation <= NORM_TOLERANCE:
            raise ValueError(
                f"Invalid quaternions: must be normalized, got norms {norms}."
            )
        object.__setattr__(self, "value", to_readonly_array(components))
        # The norms are at hand, so the mean need not recompute them to skip normalization.
        object.__setattr__(self, "_is_unit", deviation <= _UNIT_TOLERANCE)

    @cached_property
    def _is_unit(self) -> bool:
        """Whether every quaternion is normalized up to rounding."""
        deviations: FloatArray = np.abs(vector_norms(self._wxyz) - 1.0)
        return bool(np.all(deviations <= _UNIT_TOLERANCE))

    @cached_property
    @override
    def _unit_wxyz(self) -> FloatArray:
        if self._is_unit:
            return self._wxyz
        return as_readonly(UnitQuaternion.normalize(self._wxyz))

    @cached_property
    @override
    def _rotation_matrix(self) -> FloatArray:
        # Normalized quaternions give the matrix without dividing by their norms.
        matrices = UnitQuaternion.to_matrices(self._unit_wxyz, is_normalized=True)
        return as_readonly(matrices)

    @classmethod
    def from_unnormalized_components(
        cls, components: npt.ArrayLike, format: QuaternionFormat
    ) -> Self:
        """
        Create quaternions by normalizing non-unit components.

        Parameters
        ----------
        components : array_like
            Non-zero quaternions with shape (N, 4).
        format : QuaternionFormat
            Order of ``components``, kept by the result.

        Raises
        ------
        ValueError
            If ``components`` does not have shape (N, 4) or a quaternion has zero
            length.
        """
        array = Quaternions._as_components(components)
        norms = vector_norms(array)
        if np.any(np.isclose(norms, 0.0)):
            raise ValueError("Invalid quaternions: must have non-zero length.")
        return cls(value=array / norms[:, np.newaxis], format=format)

    @classmethod
    @override
    def from_rotation(
        cls,
        rotations: BatchRotation[SingleRotation],
        format: QuaternionFormat = QuaternionFormat.WXYZ,
    ) -> Self:
        """
        Convert a batch from any representation into quaternions.

        Parameters
        ----------
        rotations : BatchRotation
            Rotations to convert. Quaternions are reordered into ``format``.
        format : QuaternionFormat, default QuaternionFormat.WXYZ
            Order of the components of the result.
        """
        return cls._from_layout(cls._converted_layout(rotations), format)

    @classmethod
    @override
    def from_rotations(
        cls,
        rotations: Sequence[SingleRotation],
        format: QuaternionFormat = QuaternionFormat.WXYZ,
    ) -> Self:
        """
        Gather single rotations in any representations into a batch.

        Parameters
        ----------
        rotations : Sequence[SingleRotation]
            Rotations to gather, possibly empty.
        format : QuaternionFormat, default QuaternionFormat.WXYZ
            Order of the components of the result.
        """
        return cls._from_layout(cls._gathered_layout(rotations), format)

    @classmethod
    @override
    def identity(
        cls, count: int, format: QuaternionFormat = QuaternionFormat.WXYZ
    ) -> Self:
        """
        Create ``count`` identity rotations.

        Parameters
        ----------
        count : int
            Number of rotations.
        format : QuaternionFormat, default QuaternionFormat.WXYZ
            Order of the components of the result.

        Raises
        ------
        ValueError
            If ``count`` is negative.
        """
        return cls._from_layout(cls._identity_layout(count), format)

    @classmethod
    @override
    def random(
        cls,
        count: int,
        generator: np.random.Generator,
        format: QuaternionFormat = QuaternionFormat.WXYZ,
    ) -> Self:
        """
        Draw ``count`` rotations independently and uniformly at random from SO(3).

        Parameters
        ----------
        count : int
            Number of rotations.
        generator : numpy.random.Generator
            Source of randomness, such as ``np.random.default_rng(seed)``.
        format : QuaternionFormat, default QuaternionFormat.WXYZ
            Order of the components of the result.

        Raises
        ------
        ValueError
            If ``count`` is negative.
        """
        return cls._from_layout(cls._random_layout(count, generator), format)

    @classmethod
    @override
    def align_vectors(
        cls,
        sources: npt.ArrayLike,
        targets: npt.ArrayLike,
        weights: npt.ArrayLike | None = None,
        format: QuaternionFormat = QuaternionFormat.WXYZ,
        *,
        solver: NearestRotationSolver = NearestRotationSolver.SVD,
        degeneracy_tolerance: float = DEGENERACY_TOLERANCE,
    ) -> Self:
        """
        Estimate N rotations at once, each best mapping its ``sources`` onto its ``targets``.

        See ``BatchRotation.align_vectors`` for the method.

        Parameters
        ----------
        sources : array_like
            Vectors before the rotations, with shape (N, M, 3).
        targets : array_like
            Corresponding vectors after the rotations, with shape (N, M, 3).
        weights : array_like or None, default None
            Non-negative weights with shape (N, M). ``None`` weighs every pair
            equally.
        format : QuaternionFormat, default QuaternionFormat.WXYZ
            Order of the components of the result.
        solver : NearestRotationSolver, default NearestRotationSolver.SVD
            Decomposition that finds the optimal rotations: SVD is the
            Kabsch–Umeyama method and QUATERNION is Horn's.
        degeneracy_tolerance : float, default 1e-10
            Ratio of the second to the largest singular value of an attitude profile
            matrix below which its pairs count as collinear; finite and non-negative.

        Raises
        ------
        ValueError
            If the shapes, weights, or ``degeneracy_tolerance`` are invalid.
        """
        layout = cls._aligned_layout(
            sources, targets, weights, solver, degeneracy_tolerance
        )
        return cls._from_layout(layout, format)

    @classmethod
    @override
    def between_vectors(
        cls,
        sources: npt.ArrayLike,
        targets: npt.ArrayLike,
        format: QuaternionFormat = QuaternionFormat.WXYZ,
    ) -> Self:
        """
        Create, for each pair, the smallest rotation that turns the source direction into the target direction.

        See ``SingleRotation.between_vectors`` for the choice of axis.

        Parameters
        ----------
        sources : array_like
            Directions before the rotations with shape (N, 3), of non-zero length.
        targets : array_like
            Directions after the rotations with shape (N, 3), of non-zero length.
        format : QuaternionFormat, default QuaternionFormat.WXYZ
            Order of the components of the result.

        Raises
        ------
        ValueError
            If ``sources`` or ``targets`` is invalid.
        """
        return cls._from_layout(cls._arc_layout(sources, targets), format)

    def with_format(self, format: QuaternionFormat) -> Self:
        """
        Return the same quaternions with their components reordered into ``format``.

        Parameters
        ----------
        format : QuaternionFormat
            Order of the components of the result.
        """
        field_values: dict[str, object] = {
            name: getattr(self, name) for name in self._field_names()
        }
        field_values["value"] = format.from_wxyz(self._wxyz)
        field_values["format"] = format
        return self._trusted(field_values)

    @property
    def scalar_parts(self) -> FloatArray:
        """Return the scalar components ``w`` with shape (N,)."""
        return self.wxyz[:, 0]

    @property
    def vector_parts(self) -> FloatArray:
        """Return ``[x, y, z]`` of each quaternion with shape (N, 3)."""
        return self.wxyz[:, 1:]

    def canonical(self) -> Self:
        """
        Return the quaternions of the same rotations with non-negative scalar parts.

        When a scalar part is zero, the first non-zero component is made positive.
        The format is kept.
        """
        return self._with_layout(UnitQuaternion.canonical(self._layout))

    @override
    def _value_from_layout(self, layout: FloatArray) -> FloatArray:
        return self.format.from_wxyz(layout)

    @cached_property
    @override
    def _layout(self) -> FloatArray:
        return as_readonly(self.format.to_wxyz(self.value))

    @classmethod
    @override
    def _from_layout(
        cls, layout: FloatArray, format: QuaternionFormat = QuaternionFormat.WXYZ
    ) -> Self:
        return cls._trusted({"value": format.from_wxyz(layout), "format": format})

    @override
    def _single_with_value(self, value: FloatArray) -> Quaternion:
        return Quaternion._trusted({"value": value, "format": self.format})

    @staticmethod
    def _as_components(value: npt.ArrayLike) -> FloatArray:
        components = np.asarray(value, dtype=np.float64)
        if components.ndim != 2 or components.shape[1] != 4:
            raise ValueError(
                f"Invalid quaternions: must be a shape (N, 4) array, got shape {components.shape}."
            )
        return components
