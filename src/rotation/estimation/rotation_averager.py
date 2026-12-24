from abc import ABC, abstractmethod

from array_type import FloatArray


class RotationAverager(ABC):
    """
    Estimator of the single rotation that best summarizes a weighted set of rotations.

    Implementations take and return scalar-first unit quaternions, the cheapest
    exact representation to average in.
    """

    @abstractmethod
    def average(self, quaternions: FloatArray, weights: FloatArray) -> FloatArray:
        """
        Return the mean rotation as a unit quaternion with shape (4,), of either sign.

        Parameters
        ----------
        quaternions : FloatArray
            Unit quaternions ``[w, x, y, z]`` with shape (N, 4), N >= 1, of either sign.
        weights : FloatArray
            Non-negative weights with shape (N,) and a positive sum.
        """
