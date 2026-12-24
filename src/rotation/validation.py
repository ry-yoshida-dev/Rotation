import math

import numpy as np
import numpy.typing as npt
from array_type import FloatArray


class InputValidation:
    """
    Checks of the arrays and numbers that callers pass to rotation operations.

    Each method converts its input to float64, raises ``ValueError`` with a message
    naming the input when it is invalid, and returns the converted array.
    """

    @staticmethod
    def vectors(vectors: npt.ArrayLike, batch_size: int | None) -> FloatArray:
        """
        Return vectors to rotate, with shape (3,) or (M, 3).

        Parameters
        ----------
        vectors : array_like
            One vector or a stack of them.
        batch_size : int or None
            Length N of the batch that rotates them, which a stack of more than one
            vector must match unless N is 1, or ``None`` for a single rotation.

        Raises
        ------
        ValueError
            If ``vectors`` does not have shape (3,) or (M, 3), or if M is neither 1
            nor the batch size.
        """
        array = np.asarray(vectors, dtype=np.float64)
        if array.ndim not in (1, 2) or array.shape[-1] != 3:
            raise ValueError(
                f"Invalid vectors: must be a shape (3,) or (M, 3) array, got shape {array.shape}."
            )
        if (
            batch_size is not None
            and array.ndim == 2
            and batch_size != 1
            and len(array) not in (1, batch_size)
        ):
            raise ValueError(
                f"Invalid vectors: must have 1 or {batch_size} rows to pair with the batch, got {len(array)}."
            )
        return array

    @staticmethod
    def correspondences(
        sources: npt.ArrayLike, targets: npt.ArrayLike, ndim: int
    ) -> tuple[FloatArray, FloatArray]:
        """
        Return finite corresponding vectors with shape (M, 3), or (N, M, 3) for ``ndim`` 3, and M >= 1.

        Parameters
        ----------
        sources : array_like
            Vectors before the rotation.
        targets : array_like
            Vectors after the rotation, with the shape of ``sources``.
        ndim : int
            Expected number of axes, 2 for one problem and 3 for a stack.

        Raises
        ------
        ValueError
            If the shapes differ from the expected one or from each other, or a
            vector is not finite.
        """
        source_array = np.asarray(sources, dtype=np.float64)
        target_array = np.asarray(targets, dtype=np.float64)
        if (
            source_array.ndim != ndim
            or source_array.shape[-1] != 3
            or source_array.shape[-2] == 0
        ):
            expected = "(M, 3)" if ndim == 2 else "(N, M, 3)"
            raise ValueError(
                f"Invalid sources: must be a shape {expected} array with M >= 1, got shape {source_array.shape}."
            )
        if target_array.shape != source_array.shape:
            raise ValueError(
                f"Invalid targets: must have the shape of sources {source_array.shape}, got shape {target_array.shape}."
            )
        if not (np.isfinite(source_array).all() and np.isfinite(target_array).all()):
            raise ValueError("Invalid vectors: sources and targets must be finite.")
        return source_array, target_array

    @staticmethod
    def weights(weights: npt.ArrayLike | None, shape: tuple[int, ...]) -> FloatArray:
        """
        Return finite, non-negative weights with ``shape``, each row along the last axis with a positive weight.

        Parameters
        ----------
        weights : array_like or None
            Weights, or ``None`` for equal weights.
        shape : tuple of int
            Expected shape, (M,) for one set and (N, M) for a stack of sets.

        Raises
        ------
        ValueError
            If ``weights`` does not have ``shape``, is negative or non-finite, or has
            a row of zeros.
        """
        if weights is None:
            return np.ones(shape)
        array = np.asarray(weights, dtype=np.float64)
        if array.shape != shape:
            raise ValueError(
                f"Invalid weights: must be a shape {shape} array, got shape {array.shape}."
            )
        if not np.isfinite(array).all() or np.any(array < 0.0):
            raise ValueError("Invalid weights: must be finite and non-negative.")
        if not np.all(np.any(array > 0.0, axis=-1)):
            raise ValueError(
                "Invalid weights: each set must have at least one positive weight."
            )
        return array

    @staticmethod
    def finite_scalar(value: float, name: str) -> float:
        """
        Return a number that is finite, as a float.

        Parameters
        ----------
        value : float
            Number to check.
        name : str
            Name of the argument, for the error message.

        Raises
        ------
        ValueError
            If ``value`` is infinite or NaN.
        """
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"Invalid {name}: must be finite, got {number}.")
        return number
