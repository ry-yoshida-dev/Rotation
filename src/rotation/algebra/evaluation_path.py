"""Constants and helpers that pick how a kernel evaluates its input: Python floats, one stack, or chunks."""

import numpy as np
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
