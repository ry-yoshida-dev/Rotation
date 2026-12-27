from typing import override

import numpy as np
from array_type import FloatArray

from ...algebra import UnitQuaternionAlgebra
from ...algebra.evaluation_path import row_slices
from ..rotation_averager import RotationAverager


class ChordalL2RotationAverager(RotationAverager):
    """
    Mean minimizing the weighted sum of squared chordal distances ``|R - R_i|_F²``.

    It is the dominant eigenvector of ``Σ w_i q_i q_iᵀ`` (Markley et al., 2007), which
    equals the rotation closest to ``Σ w_i R_i``: closed form, independent of the
    quaternion signs, and within a small fraction of the spread from the geodesic
    mean for rotations less than about 90° apart.
    """

    @override
    def average(self, quaternions: FloatArray, weights: FloatArray) -> FloatArray:
        # Chunks keep the weighted copy in cache, so a long batch is read once.
        scatter = np.zeros((4, 4))
        for rows in row_slices(len(quaternions)):
            chunk = quaternions[rows]
            scatter += (weights[rows, np.newaxis] * chunk).T @ chunk
        return UnitQuaternionAlgebra.dominant_eigenvectors(scatter)
