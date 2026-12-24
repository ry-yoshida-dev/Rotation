from enum import Enum


class NearestRotationSolver(Enum):
    """
    Algorithm that finds the rotation closest to a 3×3 matrix in the Frobenius norm.

    Both return the same rotation, ``argmax trace(Rᵀ M)``, up to rounding wherever
    it is unique; they differ only in the decomposition used. Wahba's problem, the
    alignment of vector pairs, reduces to the same search for the attitude profile
    matrix.

    Attributes
    ----------
    SVD : NearestRotationSolver
        ``U diag(1, 1, det(U Vᵀ)) Vᵀ`` from the singular value decomposition
        ``M = U Σ Vᵀ``, which for vector alignment is the Kabsch–Umeyama method. The
        default and the most widely used reference.
    QUATERNION : NearestRotationSolver
        The dominant eigenvector of Davenport's symmetric 4×4 matrix built linearly
        from ``M``, which for vector alignment is Horn's method (Davenport's
        q-method). It produces a quaternion directly and is never a reflection by
        construction.
    """

    SVD = "svd"
    QUATERNION = "quaternion"
