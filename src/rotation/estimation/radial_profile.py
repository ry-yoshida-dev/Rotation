from collections.abc import Callable
from dataclasses import dataclass

from array_type import FloatArray


@dataclass(frozen=True)
class RadialProfile:
    """
    A distance between rotations as a function ``ρ(θ)`` of their relative angle, with its derivatives.

    Every function maps angles in [0, π] with any shape to values of the same shape.
    The scale is free, so ``ρ'(0) = 1`` is assumed.

    Parameters
    ----------
    distance : Callable[[FloatArray], FloatArray]
        The distance ``ρ(θ)``.
    slope : Callable[[FloatArray], FloatArray]
        The first derivative ``ρ'(θ)``.
    curvature : Callable[[FloatArray], FloatArray]
        The second derivative ``ρ''(θ)``.
    """

    distance: Callable[[FloatArray], FloatArray]
    slope: Callable[[FloatArray], FloatArray]
    curvature: Callable[[FloatArray], FloatArray]
