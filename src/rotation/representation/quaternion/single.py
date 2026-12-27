from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from typing import ClassVar, Self, cast, override

import numpy as np
import numpy.typing as npt
from array_type import FloatArray

from ...algebra import NearestRotationSolver, UnitQuaternionAlgebra
from ...algebra.evaluation_path import float_list
from ...algebra.vector_products import unit_vectors
from ..base import (
    DEGENERACY_TOLERANCE,
    InputValidator,
    RotationArithmetic,
    SingleRotation,
)
from ..base.readonly_array import as_readonly, to_readonly_array
from .arithmetic import QuaternionArithmetic
from .format import QuaternionFormat

NORM_TOLERANCE = 1e-6 + 1e-5
"""Largest accepted deviation of a quaternion's norm from 1: 1e-6 plus the relative 1e-5 of ``numpy.isclose``."""

UNIT_TOLERANCE = 8.0 * float(np.finfo(np.float64).eps)
"""Deviation of a quaternion's norm from 1 within which it counts as normalized up to rounding."""


@dataclass(frozen=True, eq=False)
class Quaternion(SingleRotation):
    """
    Rotation stored as a unit quaternion ``w + xi + yj + zk``.

    ``value`` keeps the component order given by ``format``. Operations on a
    quaternion, such as composition, inverse, and powers, return quaternions in the
    same format. Factories from other representations take a ``format`` argument.

    ``q`` and ``-q`` represent the same rotation. Composition with ``@`` is the
    Hamilton product, so its sign follows from the operands; use ``canonical`` for a
    unique sign.

    Parameters
    ----------
    value : FloatArray
        Quaternion components with shape (4,), ordered by ``format``.
    format : QuaternionFormat
        Order of the components.

    Raises
    ------
    ValueError
        If ``value`` does not have shape (4,) or its norm deviates from 1 by more than
        1.1e-5.
    """

    value: FloatArray
    format: QuaternionFormat

    _arithmetic: ClassVar[RotationArithmetic] = QuaternionArithmetic()

    def __post_init__(self) -> None:
        """Validate the quaternion and store a read-only float64 copy of it."""
        components = Quaternion._as_components(self.value)
        w, x, y, z = cast(list[float], components.tolist())
        norm = math.sqrt(w * w + x * x + y * y + z * z)
        if not abs(norm - 1.0) <= NORM_TOLERANCE:
            raise ValueError(
                f"Invalid quaternion: must be normalized, got norm {norm}."
            )
        object.__setattr__(self, "value", to_readonly_array(components))
        # The norm is at hand, so conversions need not recompute it to skip normalization.
        object.__setattr__(self, "_is_unit", abs(norm - 1.0) <= UNIT_TOLERANCE)

    @cached_property
    def _is_unit(self) -> bool:
        """Whether the quaternion is normalized up to rounding."""
        w, x, y, z = float_list(self._wxyz)
        norm = math.sqrt(w * w + x * x + y * y + z * z)
        return abs(norm - 1.0) <= UNIT_TOLERANCE

    @cached_property
    @override
    def _unit_wxyz(self) -> FloatArray:
        if self._is_unit:
            return self._wxyz
        return as_readonly(UnitQuaternionAlgebra.normalize(self._wxyz))

    @classmethod
    def from_unnormalized_components(
        cls, components: npt.ArrayLike, format: QuaternionFormat
    ) -> Self:
        """
        Create a quaternion by normalizing non-unit components.

        Parameters
        ----------
        components : array_like
            Quaternion with shape (4,), of any non-zero length.
        format : QuaternionFormat
            Order of ``components``, kept by the result.

        Raises
        ------
        ValueError
            If ``components`` does not have shape (4,), is not finite, or has zero
            length.
        """
        array = Quaternion._as_components(components)
        InputValidator.require_directions(array, "quaternion")
        return cls(value=unit_vectors(array), format=format)

    @classmethod
    @override
    def from_rotation(
        cls,
        rotation: SingleRotation,
        format: QuaternionFormat = QuaternionFormat.WXYZ,
    ) -> Self:
        """
        Convert a rotation from any representation into a quaternion.

        Parameters
        ----------
        rotation : SingleRotation
            Rotation to convert. A quaternion is reordered into ``format``.
        format : QuaternionFormat, default QuaternionFormat.WXYZ
            Order of the components of the result.
        """
        return cls._from_layout(cls._converted_layout(rotation), format)

    @classmethod
    @override
    def identity(cls, format: QuaternionFormat = QuaternionFormat.WXYZ) -> Self:
        """
        Create the identity rotation.

        Parameters
        ----------
        format : QuaternionFormat, default QuaternionFormat.WXYZ
            Order of the components of the result.
        """
        return cls._from_layout(cls._identity_layout(), format)

    @classmethod
    @override
    def random(
        cls,
        generator: np.random.Generator,
        format: QuaternionFormat = QuaternionFormat.WXYZ,
    ) -> Self:
        """
        Draw a rotation uniformly at random from SO(3).

        Parameters
        ----------
        generator : numpy.random.Generator
            Source of randomness, such as ``np.random.default_rng(seed)``.
        format : QuaternionFormat, default QuaternionFormat.WXYZ
            Order of the components of the result.
        """
        return cls._from_layout(cls._random_layout(generator), format)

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
        Estimate the rotation that best maps ``sources`` onto ``targets``.

        See ``SingleRotation.align_vectors`` for the method.

        Parameters
        ----------
        sources : array_like
            Vectors before the rotation, with shape (M, 3).
        targets : array_like
            Corresponding vectors after the rotation, with shape (M, 3).
        weights : array_like or None, default None
            Non-negative weight of each pair with shape (M,). ``None`` weighs every
            pair equally.
        format : QuaternionFormat, default QuaternionFormat.WXYZ
            Order of the components of the result.
        solver : NearestRotationSolver, default NearestRotationSolver.SVD
            Decomposition that finds the optimal rotation: SVD is the Kabsch–Umeyama
            method and QUATERNION is Horn's.
        degeneracy_tolerance : float, default 1e-10
            Ratio of the second to the largest singular value of the attitude
            profile matrix below which the pairs count as collinear; finite and
            non-negative.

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
        source: npt.ArrayLike,
        target: npt.ArrayLike,
        format: QuaternionFormat = QuaternionFormat.WXYZ,
    ) -> Self:
        """
        Create the smallest rotation that turns the direction of ``source`` into that of ``target``.

        See ``SingleRotation.between_vectors`` for the choice of axis.

        Parameters
        ----------
        source : array_like
            Direction before the rotation with shape (3,), of any non-zero length.
        target : array_like
            Direction after the rotation with shape (3,), of any non-zero length.
        format : QuaternionFormat, default QuaternionFormat.WXYZ
            Order of the components of the result.

        Raises
        ------
        ValueError
            If ``source`` or ``target`` does not have shape (3,), is not finite, or
            has zero length.
        """
        return cls._from_layout(cls._arc_layout(source, target), format)

    def with_format(self, format: QuaternionFormat) -> Self:
        """
        Return the same quaternion with its components reordered into ``format``.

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
    def is_scalar_first(self) -> bool:
        """Return whether ``value`` stores the scalar component first."""
        return self.format.is_scalar_first

    @property
    def scalar_part(self) -> float:
        """Return the scalar component ``w``, the cosine of half the angle."""
        return cast(float, self.wxyz[0])

    @property
    def vector_part(self) -> FloatArray:
        """Return ``[x, y, z]``, the axis scaled by the sine of half the angle."""
        return self.wxyz[1:]

    def canonical(self) -> Self:
        """
        Return the quaternion of the same rotation with a non-negative scalar part.

        When the scalar part is zero, the first non-zero component is made positive,
        so every rotation has exactly one canonical quaternion. The format is kept.
        """
        return self._with_layout(UnitQuaternionAlgebra.canonical(self._layout))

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

    @staticmethod
    def _as_components(value: npt.ArrayLike) -> FloatArray:
        components = np.asarray(value, dtype=np.float64)
        if components.shape != (4,):
            raise ValueError(
                f"Invalid quaternion: must be a shape (4,) array, got shape {components.shape}."
            )
        return components
