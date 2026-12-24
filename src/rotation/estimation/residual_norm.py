from enum import Enum


class ResidualNorm(Enum):
    """
    Norm of the distances from a mean rotation to the rotations that it summarizes.

    Attributes
    ----------
    L2 : ResidualNorm
        The weighted sum of squared distances: the mean, optimal for Gaussian noise.
        The default.
    L1 : ResidualNorm
        The weighted sum of distances: the median, which a single outlier can move
        by only a bounded amount.
    """

    L2 = "l2"
    L1 = "l1"

    @property
    def is_robust(self) -> bool:
        """
        Whether a single outlier can move the estimate by only a bounded amount.

        Returns
        -------
        bool
            ``True`` only for L1.
        """
        return self is ResidualNorm.L1
