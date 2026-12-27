from __future__ import annotations

from abc import ABC
from collections.abc import Mapping
from dataclasses import Field, fields
from functools import cached_property
from typing import ClassVar, Self, cast

import numpy as np
import numpy.typing as npt
from array_type import FloatArray

from ...algebra import ExponentialMap, SkewSymmetricConverter, UnitQuaternionAlgebra
from ...algebra.vector_products import matrix_vector_products, vector_norms
from .arithmetic import RotationArithmetic
from .array_form import ArrayForm
from .input_validator import InputValidator
from .perturbation import Perturbation
from .readonly_array import as_readonly

_FIELD_NAMES: dict[type, frozenset[str]] = {}
"""Names of the dataclass fields of each concrete class, filled on first use."""


class RotationRepresentation(ABC):
    """
    Operations shared by every rotation representation, single or batch.

    Each concrete class stores its own array and delegates the arithmetic to its
    ``RotationArithmetic``. Conversions to the other array forms are computed once,
    on first use, and returned read-only. Operations return a new instance of the
    class they are called on, created without validating or copying results that
    are valid by construction.
    """

    value: FloatArray
    """Stored array, whose shape and layout depend on the representation."""

    _arithmetic: ClassVar[RotationArithmetic]
    """Arithmetic of the representation's canonical layout."""

    _is_batch: ClassVar[bool]
    """Whether instances hold a batch of rotations rather than one."""

    __dataclass_fields__: ClassVar[dict[str, Field[object]]]
    """Fields of the concrete dataclass."""

    def __setstate__(self, state: Mapping[str, object]) -> None:
        """Restore a copied or unpickled rotation, whose arrays NumPy may have made writable, as read-only."""
        field_names = self._field_names()
        for name, attribute in state.items():
            if isinstance(attribute, np.ndarray) and (
                name == "value" or name not in field_names
            ):
                attribute.setflags(write=False)
            object.__setattr__(self, name, attribute)

    @classmethod
    def _from_layout(cls, layout: FloatArray) -> Self:
        """Create an instance from an array in the canonical layout that is valid by construction."""
        return cls._trusted({"value": layout})

    @classmethod
    def _field_names(cls) -> frozenset[str]:
        """Return the names of the dataclass fields of this class, excluding class variables."""
        names = _FIELD_NAMES.get(cls)
        if names is None:
            names = frozenset(field.name for field in fields(cls))
            _FIELD_NAMES[cls] = names
        return names

    @classmethod
    def _trusted(cls, field_values: Mapping[str, object]) -> Self:
        """
        Create an instance from field values that are valid by construction, without validating or copying them.

        ``value`` must be a float64 array that nothing else writes to, such as a fresh
        result or a view of another rotation's read-only value; it is made read-only.
        When a field of a subclass is missing, the constructor fills in its default
        and validates the instance instead.
        """
        if frozenset(field_values) != cls._field_names():
            return cls(**field_values)
        instance = object.__new__(cls)
        for name, field_value in field_values.items():
            object.__setattr__(instance, name, field_value)
        _ = as_readonly(cast(FloatArray, field_values["value"]))
        return instance

    def _with_value(self, value: FloatArray) -> Self:
        """Return an instance of this class storing ``value`` and every other field of this instance."""
        field_values: dict[str, object] = {
            name: getattr(self, name) for name in self._field_names()
        }
        field_values["value"] = value
        return self._trusted(field_values)

    def _with_layout(self, layout: FloatArray) -> Self:
        return self._with_value(self._value_from_layout(layout))

    def _value_from_layout(self, layout: FloatArray) -> FloatArray:
        """Return an array in the canonical layout in the stored layout of this instance."""
        return layout

    @cached_property
    def _layout(self) -> FloatArray:
        """The stored ``value`` in the canonical layout of the arithmetic."""
        return self.value

    @cached_property
    def _rotation_matrix(self) -> FloatArray:
        return as_readonly(self._arithmetic.to_rotation_matrices(self._layout))

    @cached_property
    def _rotation_vector(self) -> FloatArray:
        return as_readonly(self._arithmetic.to_rotation_vectors(self._layout))

    @cached_property
    def _wxyz(self) -> FloatArray:
        return as_readonly(self._arithmetic.to_wxyz(self._layout))

    @cached_property
    def _unit_wxyz(self) -> FloatArray:
        """Quaternions normalized up to rounding, which conversions to quaternions return."""
        return self._wxyz

    @cached_property
    def _xyzw(self) -> FloatArray:
        return as_readonly(np.roll(self._wxyz, -1, axis=-1))

    @cached_property
    def _angles(self) -> FloatArray:
        return as_readonly(np.asarray(self._arithmetic.angles(self._layout)))

    def _form(self, form: ArrayForm) -> FloatArray:
        """Return this rotation in ``form``, computed once and cached."""
        match form:
            case ArrayForm.ROTATION_MATRIX:
                return self._rotation_matrix
            case ArrayForm.ROTATION_VECTOR:
                return self._rotation_vector
            case ArrayForm.UNIT_WXYZ:
                return self._unit_wxyz

    @classmethod
    def _converted_layout(cls, rotation: RotationRepresentation) -> FloatArray:
        """Return ``rotation``, of any representation, in the canonical layout of this class."""
        arithmetic = cls._arithmetic
        array = rotation._form(arithmetic.layout_form)
        match arithmetic.layout_form:
            case ArrayForm.ROTATION_MATRIX:
                return arithmetic.from_rotation_matrices(array)
            case ArrayForm.ROTATION_VECTOR:
                return arithmetic.from_rotation_vectors(array)
            case ArrayForm.UNIT_WXYZ:
                return arithmetic.from_wxyz(array)

    def _composed_layout(
        self, left: RotationRepresentation, right: RotationRepresentation
    ) -> FloatArray:
        """Return the rotations applying ``right`` first and then ``left`` in the canonical layout."""
        form = self._arithmetic.composition_form
        return self._arithmetic.compose(left._form(form), right._form(form))

    @property
    def rotation_matrix(self) -> FloatArray:
        """
        Return the rotation as a matrix in the column-vector convention ``v_new = R @ v``.

        The shape is (3, 3) for a single rotation and (N, 3, 3) for a batch. Rotation
        matrices return their stored value. The array is computed once and is
        read-only.
        """
        return self._rotation_matrix

    @property
    def rotation_vector(self) -> FloatArray:
        """
        Return the rotation as an axis scaled by the angle in radians.

        The shape is (3,) for a single rotation and (N, 3) for a batch. Rotation
        vectors return their stored value; other representations return the vector
        whose length lies in [0, π]. The array is computed once and is read-only.
        """
        return self._rotation_vector

    @property
    def wxyz(self) -> FloatArray:
        """
        Return the rotation as unit quaternion components in scalar-first order.

        The shape is (4,) for a single rotation and (N, 4) for a batch. Quaternions
        return their stored components; other representations return either sign,
        since ``q`` and ``-q`` are the same rotation. The array is computed once and
        is read-only.
        """
        return self._wxyz

    @property
    def xyzw(self) -> FloatArray:
        """
        Return the rotation as unit quaternion components in scalar-last order.

        The shape is (4,) for a single rotation and (N, 4) for a batch. The array is
        computed once and is read-only.
        """
        return self._xyzw

    @property
    def inverse(self) -> Self:
        """Return the inverse rotation, which undoes this one, in the same representation."""
        return self._with_layout(self._arithmetic.inverse(self._layout))

    def __pow__(self, exponent: float) -> Self:
        """
        Return the rotation about the same axis by ``exponent`` times the angle.

        The angle used is the one in [0, π], so ``r ** 0.5`` is the rotation halfway
        along the shortest path from the identity to ``r``. Integer exponents equal
        repeated composition, ``r ** 1`` equals ``r`` and ``r ** -1`` equals
        ``r.inverse`` exactly.

        Raises
        ------
        ValueError
            If ``exponent`` is infinite or NaN.
        """
        value = InputValidator.finite_scalar(exponent, "exponent")
        if value == 1.0:
            return self._with_layout(self._converted_layout(self))
        if value == -1.0:
            return self.inverse
        return self._with_layout(self._scaled_layout(value))

    def apply(self, vectors: npt.ArrayLike) -> FloatArray:
        """
        Rotate vectors, computing ``R @ v`` for each vector ``v``.

        Parameters
        ----------
        vectors : array_like
            One vector with shape (3,) or several with shape (M, 3). A batch of N
            rotations takes either one vector, applied to every rotation, or N
            vectors, applied pairwise.

        Returns
        -------
        FloatArray
            Rotated vectors with shape (3,) when a single rotation is applied to one
            vector, and (N, 3) or (M, 3) otherwise.

        Raises
        ------
        ValueError
            If ``vectors`` does not have shape (3,) or (M, 3), or if a batch and the
            vectors have different, non-one lengths.
        """
        array = self._as_vectors(vectors)
        matrices = self.rotation_matrix
        if not self._is_batch:
            return array @ matrices.T
        return matrix_vector_products(matrices, array)

    def apply_jacobian(
        self, vectors: npt.ArrayLike, perturbation: Perturbation = Perturbation.LEFT
    ) -> FloatArray:
        """
        Return the derivative of the rotated vectors ``R @ v`` with respect to a perturbation ``δ`` of ``R``.

        The derivative at ``δ = 0`` is ``-[R v]×`` for ``exp(δ) R``, ``-R [v]×`` for
        ``R exp(δ)``, and ``-[R v]× J_l(ω)`` for ``exp(ω + δ)``, with the left Jacobian
        ``J_l`` at the rotation vector ``ω`` that ``rotation_vector`` returns.

        Parameters
        ----------
        vectors : array_like
            Vectors with the shapes ``apply`` accepts.
        perturbation : Perturbation, default Perturbation.LEFT
            How ``δ`` perturbs the rotation.

        Returns
        -------
        FloatArray
            Jacobians ``∂(R v) / ∂δ`` with the shape of ``apply``'s result followed by
            (3,).

        Raises
        ------
        ValueError
            If ``vectors`` does not have a shape that ``apply`` accepts.
        """
        rotated = self.apply(vectors)
        match perturbation:
            case Perturbation.LEFT:
                return -SkewSymmetricConverter.from_vectors(rotated)
            case Perturbation.RIGHT:
                skews = SkewSymmetricConverter.from_vectors(self._as_vectors(vectors))
                return -cast(FloatArray, np.matmul(self.rotation_matrix, skews))
            case Perturbation.ROTATION_VECTOR:
                jacobians = ExponentialMap.left_jacobians(self.rotation_vector)
                skews = SkewSymmetricConverter.from_vectors(rotated)
                return -cast(FloatArray, np.matmul(skews, jacobians))

    def _scaled_layout(self, exponents: float | FloatArray) -> FloatArray:
        """Return the rotations about the same axes by ``exponents`` times their angles in [0, π]."""
        vectors = ExponentialMap.reduce(self.rotation_vector)
        if isinstance(exponents, np.ndarray):
            vectors = exponents[..., np.newaxis] * vectors
        else:
            vectors = exponents * vectors
        return self._arithmetic.from_rotation_vectors(vectors)

    def _interpolated_layout(
        self, other: RotationRepresentation, fractions: float | FloatArray
    ) -> FloatArray:
        """Return ``self ∘ (self⁻¹ ∘ other) ** fractions`` in the canonical layout."""
        relative = ExponentialMap.from_wxyz(
            UnitQuaternionAlgebra.relative(self._unit_wxyz, other._unit_wxyz)
        )
        steps: FloatArray
        if isinstance(fractions, np.ndarray):
            steps = fractions[..., np.newaxis] * relative
        else:
            steps = fractions * relative
        product = UnitQuaternionAlgebra.multiply(
            self._unit_wxyz, ExponentialMap.to_wxyz(steps)
        )
        return self._arithmetic.from_wxyz(UnitQuaternionAlgebra.normalize(product))

    def _relative_angles(self, other: RotationRepresentation) -> FloatArray:
        form = self._arithmetic.composition_form
        return self._arithmetic.relative_angles(self._form(form), other._form(form))

    def _as_vectors(self, vectors: npt.ArrayLike) -> FloatArray:
        return InputValidator.vectors(
            vectors, len(self.value) if self._is_batch else None
        )

    @staticmethod
    def _random_wxyz(
        generator: np.random.Generator, shape: tuple[int, ...]
    ) -> FloatArray:
        # Normalized 4D Gaussian samples are uniform on the unit quaternions, hence on SO(3).
        components = generator.standard_normal((*shape, 4))
        components /= vector_norms(components, keepdims=True)
        return components
