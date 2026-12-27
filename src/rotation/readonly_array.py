import numpy as np
import numpy.typing as npt
from array_type import FloatArray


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
