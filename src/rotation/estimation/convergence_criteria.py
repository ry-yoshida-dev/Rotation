import math
from dataclasses import dataclass
from numbers import Integral


@dataclass(frozen=True)
class ConvergenceCriteria:
    """
    When an iterative estimate on SO(3) stops.

    The iteration stops as soon as one update rotates the estimate by less than
    ``tolerance``, or after ``max_iterations`` updates, whichever comes first.

    Parameters
    ----------
    max_iterations : int, default 100
        Largest number of updates, at least 1.
    tolerance : float, default 1e-12
        Angle in radians of an update below which the estimate counts as converged,
        in (0, π].

    Raises
    ------
    TypeError
        If ``max_iterations`` is not an integer.
    ValueError
        If ``max_iterations`` is less than 1 or ``tolerance`` is outside (0, π].
    """

    max_iterations: int = 100
    tolerance: float = 1e-12

    def __post_init__(self) -> None:
        """Validate the limits."""
        if isinstance(self.max_iterations, bool) or not isinstance(
            self.max_iterations, Integral
        ):
            raise TypeError(
                f"Invalid max_iterations: must be an integer, got {self.max_iterations!r}."
            )
        if self.max_iterations < 1:
            raise ValueError(
                f"Invalid max_iterations: must be at least 1, got {self.max_iterations}."
            )
        if not 0.0 < self.tolerance <= math.pi:
            raise ValueError(
                f"Invalid tolerance: must be in (0, π], got {self.tolerance}."
            )


DEFAULT_CONVERGENCE_CRITERIA = ConvergenceCriteria()
"""Criteria used when none are given: at most 100 updates, down to 1e-12 radians."""
