import numpy as np
from array_type import FloatArray


class SkewSymmetricConverter:
    """
    Conversions between 3-vectors and 3×3 skew-symmetric matrices.

    The skew-symmetric matrix ``[ω]×`` of ``ω`` satisfies ``[ω]× @ v = ω × v``. It is
    the Lie algebra element so(3) of the rotation vector ``ω``: the hat map builds it,
    and the vee map recovers ``ω``. Every method takes a stack with shape (..., 3) or
    (..., 3, 3) and works on all of it at once.
    """

    @staticmethod
    def from_vectors(vectors: FloatArray) -> FloatArray:
        """
        Return the skew-symmetric matrix of each vector, the hat map.

        Parameters
        ----------
        vectors : FloatArray
            Vectors with shape (..., 3).

        Returns
        -------
        FloatArray
            Matrices with shape (..., 3, 3).
        """
        # Converting first keeps the negations of unsigned integers from wrapping around.
        vectors = vectors.astype(np.result_type(vectors, 1.0), copy=False)
        matrices = np.zeros((*vectors.shape[:-1], 3, 3), dtype=vectors.dtype)
        matrices[..., 0, 1] = -vectors[..., 2]
        matrices[..., 0, 2] = vectors[..., 1]
        matrices[..., 1, 0] = vectors[..., 2]
        matrices[..., 1, 2] = -vectors[..., 0]
        matrices[..., 2, 0] = -vectors[..., 1]
        matrices[..., 2, 1] = vectors[..., 0]
        return matrices

    @staticmethod
    def to_vectors(matrices: FloatArray, *, atol: float = 1e-6) -> FloatArray:
        """
        Return the vector of each skew-symmetric matrix, the vee map.

        Parameters
        ----------
        matrices : FloatArray
            Skew-symmetric matrices with shape (..., 3, 3).
        atol : float, default 1e-6
            Absolute tolerance of the skew-symmetry check.

        Returns
        -------
        FloatArray
            Vectors with shape (..., 3).

        Raises
        ------
        ValueError
            If a matrix is not skew-symmetric.
        """
        if not np.allclose(matrices, -np.swapaxes(matrices, -1, -2), atol=atol):
            raise ValueError("Invalid matrix: must be skew-symmetric.")
        return np.stack(
            [matrices[..., 2, 1], matrices[..., 0, 2], matrices[..., 1, 0]], axis=-1
        )
