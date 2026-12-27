from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import cast

import numpy as np
from array_type import FloatArray

from ..evaluation_path import CHUNK_ROWS, row_slices

type QuadraticFormula = Callable[[Sequence[FloatArray]], Sequence[FloatArray]]
"""Quadratic formula evaluated on one array per component, such as a quaternion's matrix."""

QUADRATIC_TENSOR_ROWS = 80
"""Rows up to which a quadratic map multiplies row-major outer products by its tensor.

Measured on Apple Silicon with single-threaded BLAS for the rotation matrix of a
quaternion: the row-major outer product is faster up to about 80 rows (4.2 µs at 64
rows against 4.7 µs for the distinct products), and the distinct products beyond.
"""


@dataclass(frozen=True)
class QuadraticMap:
    """
    A quadratic map ``f(a)`` evaluated on stacks of vectors as matrix products with its coefficients.

    Each output component is ``Σ T[i, j, k] a_i a_j``. Short stacks multiply the
    flattened outer products ``a aᵀ`` by the symmetric tensor ``T``, which costs a
    fixed number of NumPy calls. Long stacks form only the distinct products
    ``a_i a_{i+d}``, taken from shifted slices of the components, and multiply them
    by the matching coefficients in chunks that stay in cache. The coefficients are
    derived from the formula by polarization on basis vectors, so the formula, which
    also evaluates one rotation with floats, remains the only definition of the map.

    Parameters
    ----------
    formula : QuadraticFormula
        The map, evaluated on one array per component.
    size : int
        Number of components S of the input.
    """

    formula: QuadraticFormula
    size: int
    tensor: FloatArray = field(init=False)
    """Symmetric coefficients ``T`` with shape (S * S, K)."""
    pair_coefficients: FloatArray = field(init=False)
    """Coefficients of the distinct products, shape (K, S (S + 1) / 2), ordered by offset d, then i."""

    def __post_init__(self) -> None:
        """Derive the coefficients from the formula."""
        size = self.size
        basis = np.eye(size)
        # f(e_i + e_j) - f(e_i) - f(e_j) is the coefficient of a_i a_j, split over T[i, j] and T[j, i].
        sums = basis[:, np.newaxis, :] + basis[np.newaxis, :, :]
        squares = self._evaluate_formula(basis)
        crosses = self._evaluate_formula(sums.reshape(size * size, size))
        tensor = 0.5 * (
            crosses.reshape(size, size, -1)
            - squares[:, np.newaxis, :]
            - squares[np.newaxis, :, :]
        )
        tensor[np.arange(size), np.arange(size)] = squares
        rows = [
            tensor[index, index + offset] * (1.0 if offset == 0 else 2.0)
            for offset in range(size)
            for index in range(size - offset)
        ]
        object.__setattr__(self, "tensor", tensor.reshape(size * size, -1))
        object.__setattr__(self, "pair_coefficients", np.stack(rows, axis=-1))

    @property
    def width(self) -> int:
        """Return the number of output components K."""
        return len(self.pair_coefficients)

    def __call__(self, values: FloatArray) -> FloatArray:
        """
        Evaluate the map on each vector of a stack.

        Parameters
        ----------
        values : FloatArray
            Inputs with shape (..., S), in any memory order.

        Returns
        -------
        FloatArray
            Outputs with shape (..., K).
        """
        return self._evaluate_stack(values, is_ratio=False)

    def ratios(self, values: FloatArray) -> FloatArray:
        """
        Evaluate the map on each vector of a stack and divide the other outputs by the last one.

        This evaluates rational maps whose numerators and denominator are quadratics
        of the same degree, such as a rotation matrix from a quaternion of any norm.

        Parameters
        ----------
        values : FloatArray
            Inputs with shape (..., S), in any memory order.

        Returns
        -------
        FloatArray
            Ratios with shape (..., K - 1).
        """
        return self._evaluate_stack(values, is_ratio=True)

    def _evaluate_stack(self, values: FloatArray, *, is_ratio: bool) -> FloatArray:
        is_rows = values.ndim == 2
        rows = values if is_rows else values.reshape(-1, self.size)
        if len(rows) <= QUADRATIC_TENSOR_ROWS:
            outer = np.multiply(
                rows[:, :, np.newaxis], rows[:, np.newaxis, :], order="C"
            )
            flat = outer.reshape(len(rows), self.size * self.size)
            outputs = cast(FloatArray, np.matmul(flat, self.tensor))
            if is_ratio:
                outputs = outputs[:, :-1] / outputs[:, -1:]
        else:
            outputs = self._evaluate_components(rows, is_ratio=is_ratio)
        if is_rows:
            return outputs
        return outputs.reshape(values.shape[:-1] + (outputs.shape[-1],))

    def _evaluate_components(self, rows: FloatArray, *, is_ratio: bool) -> FloatArray:
        size = self.size
        count = len(rows)
        width = self.width - 1 if is_ratio else self.width
        outputs = np.empty((count, width), dtype=np.float64)
        buffer = np.empty((len(self.pair_coefficients.T), min(count, CHUNK_ROWS)))
        for columns in row_slices(count):
            # Component-major chunks make every slice below contiguous; rows are
            # transposed in cache, and component-major input is used as it is.
            chunk = rows[columns].T
            if chunk.strides[-1] != chunk.itemsize:
                chunk = np.ascontiguousarray(chunk)
            products = buffer[:, : len(chunk.T)]
            start = 0
            for offset in range(size):
                stop = start + size - offset
                _ = np.multiply(
                    chunk[: size - offset], chunk[offset:], out=products[start:stop]
                )
                start = stop
            # Row-major results straight from BLAS, whose transposed operands are free.
            if is_ratio:
                values = cast(FloatArray, products.T @ self.pair_coefficients.T)
                _ = np.divide(values[:, :-1], values[:, -1:], out=outputs[columns])
            else:
                _ = np.matmul(
                    products.T, self.pair_coefficients.T, out=outputs[columns]
                )
        return outputs

    def _evaluate_formula(self, values: FloatArray) -> FloatArray:
        components = [values.T[index, ...] for index in range(self.size)]
        return np.stack(self.formula(components), axis=-1)
