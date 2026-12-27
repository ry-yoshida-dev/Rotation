from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import cast

import numpy as np
from array_type import FloatArray

from ..evaluation_path import CHUNK_ROWS, row_slices

type BilinearFormula = Callable[
    [Sequence[FloatArray], Sequence[FloatArray]], Sequence[FloatArray]
]
"""Bilinear formula evaluated on one array per component, such as a quaternion product."""

BILINEAR_TENSOR_ROWS = 192
"""Rows up to which a bilinear map multiplies row-major outer products by its tensor.

Measured on Apple Silicon with single-threaded BLAS for the quaternion product: the
row-major outer product is faster up to about 200 rows (8.1 µs at 192 rows against
8.6 µs component-major), and the component-major products beyond.
"""


@dataclass(frozen=True)
class BilinearMap:
    """
    A bilinear map ``f(a, b)`` evaluated on stacks of vectors as matrix products with its coefficients.

    Each output component is ``Σ T[i, j, k] a_i b_j``. Short stacks multiply the
    flattened row-major outer products ``a bᵀ`` by the tensor ``T``, which costs a
    fixed number of NumPy calls. Long stacks form the same products component by
    component, in chunks that stay in cache, so that every product is one
    contiguous multiplication. The tensor is derived from the formula by evaluating
    it on pairs of basis vectors, so the formula, which also evaluates one pair with
    floats, remains the only definition of the map.

    Parameters
    ----------
    formula : BilinearFormula
        The map, evaluated on one array per component.
    left_size : int
        Number of components L of the left input.
    right_size : int
        Number of components R of the right input.
    """

    formula: BilinearFormula
    left_size: int
    right_size: int
    tensor: FloatArray = field(init=False)
    """Coefficients ``T`` with shape (L * R, K)."""

    def __post_init__(self) -> None:
        """Derive the tensor from the formula."""
        # Column i * R + j holds the basis pair (e_i, e_j), so the outputs are the rows of T.
        lefts = np.repeat(np.eye(self.left_size), self.right_size, axis=1)
        rights = np.tile(np.eye(self.right_size), (1, self.left_size))
        components = self.formula(
            [lefts[index, ...] for index in range(self.left_size)],
            [rights[index, ...] for index in range(self.right_size)],
        )
        object.__setattr__(self, "tensor", np.stack(components, axis=-1))

    @property
    def width(self) -> int:
        """Return the number of output components K."""
        return len(self.tensor.T)

    def __call__(self, left: FloatArray, right: FloatArray) -> FloatArray:
        """
        Evaluate the map on corresponding vectors of two stacks, broadcasting the leading axes.

        Parameters
        ----------
        left : FloatArray
            Left inputs with shape (..., L).
        right : FloatArray
            Right inputs with shape (..., R).

        Returns
        -------
        FloatArray
            Outputs with shape (..., K).
        """
        if left.ndim == 2 and left.shape[:-1] == right.shape[:-1]:
            return self._evaluate_rows(left, right)
        leading = np.broadcast_shapes(left.shape[:-1], right.shape[:-1])
        lefts = np.broadcast_to(left, leading + (self.left_size,))
        rights = np.broadcast_to(right, leading + (self.right_size,))
        rows = self._evaluate_rows(
            lefts.reshape(-1, self.left_size), rights.reshape(-1, self.right_size)
        )
        return rows.reshape(leading + (self.width,))

    def _evaluate_rows(self, left: FloatArray, right: FloatArray) -> FloatArray:
        count = len(left)
        if count <= BILINEAR_TENSOR_ROWS:
            outer = np.multiply(
                left[:, :, np.newaxis], right[:, np.newaxis, :], order="C"
            )
            flat = outer.reshape(count, self.left_size * self.right_size)
            return cast(FloatArray, np.matmul(flat, self.tensor))
        outputs = np.empty((count, self.width), dtype=np.float64)
        buffer = np.empty((self.left_size, self.right_size, min(count, CHUNK_ROWS)))
        for rows in row_slices(count):
            # Component-major chunks, copied in cache, make every product contiguous.
            lefts = np.ascontiguousarray(left[rows].T)
            rights = np.ascontiguousarray(right[rows].T)
            products = buffer[..., : len(lefts.T)]
            _ = np.multiply(
                lefts[:, np.newaxis, :], rights[np.newaxis, :, :], out=products
            )
            flat = products.reshape(self.left_size * self.right_size, len(lefts.T))
            # Row-major results straight from BLAS, whose transposed operand is free.
            _ = np.matmul(flat.T, self.tensor, out=outputs[rows])
        return outputs
