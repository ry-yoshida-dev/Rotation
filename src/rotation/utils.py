from typing import cast

import numpy as np
import numpy.typing as npt
from array_type import FloatArray

SMALLEST_LENGTH = float(np.finfo(np.float64).smallest_subnormal)
"""Smallest positive length, which replaces a zero length in divisions whose numerator is then zero."""

CHUNK_ROWS = 8192
"""Rows per chunk of the kernels that split long stacks so that their temporaries stay in cache."""


def row_slices(count: int) -> list[slice]:
    """Return consecutive slices of at most ``CHUNK_ROWS`` rows that cover ``count`` rows."""
    return [slice(start, start + CHUNK_ROWS) for start in range(0, count, CHUNK_ROWS)]


def is_single(array: FloatArray, element_ndim: int) -> bool:
    """
    Return whether ``array`` holds one element, either alone or as a stack of one.

    Kernels evaluate such arrays with Python floats, which avoids NumPy's per-call
    overhead.
    """
    return array.ndim == element_ndim or (
        array.ndim == element_ndim + 1 and len(array) == 1
    )


def float_list(array: FloatArray) -> list[float]:
    """Return the entries of ``array`` in row-major order as Python floats."""
    entries: list[float] = array.ravel().tolist()
    return entries


def to_readonly_array(value: npt.ArrayLike) -> FloatArray:
    """Return a C-contiguous float64 copy of ``value`` whose ``writeable`` flag is disabled."""
    readonly_value: FloatArray = np.array(value, dtype=np.float64, copy=True, order="C")
    readonly_value.setflags(write=False)
    return readonly_value


def as_readonly(array: FloatArray) -> FloatArray:
    """
    Return ``array`` with its ``writeable`` flag disabled, without copying.

    Use it only for arrays that nothing else writes to, such as fresh results and
    views of read-only arrays.
    """
    array.setflags(write=False)
    return array


def dot_products(left: FloatArray, right: FloatArray) -> FloatArray:
    """Return the dot product of corresponding vectors along the last axis, broadcasting the rest."""
    # NumPy types the result of einsum as Any.
    return cast(FloatArray, np.einsum("...i,...i->...", left, right))


def cross_products(left: FloatArray, right: FloatArray) -> FloatArray:
    """Return the cross product of corresponding 3-vectors along the last axis, broadcasting the rest."""
    # Explicit components avoid the axis bookkeeping that makes numpy.cross slow for small inputs.
    l0, l1, l2 = left[..., 0], left[..., 1], left[..., 2]
    r0, r1, r2 = right[..., 0], right[..., 1], right[..., 2]
    products = np.empty(np.broadcast_shapes(left.shape, right.shape), dtype=np.float64)
    products[..., 0] = l1 * r2 - (l2 * r1)
    products[..., 1] = l2 * r0 - (l0 * r2)
    products[..., 2] = l0 * r1 - (l1 * r0)
    return products


def matrix_vector_products(matrices: FloatArray, vectors: FloatArray) -> FloatArray:
    """Return ``M @ v`` for corresponding matrices (..., K, L) and vectors (..., L)."""
    return cast(FloatArray, np.einsum("...ij,...j->...i", matrices, vectors))


def vector_norms(vectors: FloatArray, *, keepdims: bool = False) -> FloatArray:
    """Return the Euclidean norm of each vector along the last axis of ``vectors``."""
    norms = np.sqrt(dot_products(vectors, vectors))
    return norms[..., np.newaxis] if keepdims else norms
