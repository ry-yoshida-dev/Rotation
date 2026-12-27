from typing import cast

import numpy as np
from array_type import FloatArray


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


def unit_vectors(vectors: FloatArray) -> FloatArray:
    """
    Return each vector along the last axis of ``vectors`` divided by its length, and zero vectors unchanged.

    Dividing by the largest component first keeps the squares clear of underflow and
    overflow, so every finite vector of non-zero length has a direction.
    """
    largest = np.max(np.abs(vectors), axis=-1, keepdims=True)
    is_zero = largest <= 0.0
    scaled = vectors / np.where(is_zero, 1.0, largest)
    return scaled / np.where(is_zero, 1.0, vector_norms(scaled, keepdims=True))
