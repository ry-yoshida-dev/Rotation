from typing import Protocol, Self


class RingElement(Protocol):
    """
    A value with ring arithmetic: a float, or an array of floats combined elementwise.

    Polynomial formulas typed with it evaluate one rotation with Python floats, which
    avoids NumPy's per-call overhead, and a stack of rotations with one array per
    component, so both paths share a single definition of each formula.
    """

    def __add__(self, other: Self | float, /) -> Self:
        """Return the sum."""
        ...

    def __radd__(self, other: float, /) -> Self:
        """Return the sum with a float on the left."""
        ...

    def __sub__(self, other: Self | float, /) -> Self:
        """Return the difference."""
        ...

    def __rsub__(self, other: float, /) -> Self:
        """Return the difference from a float on the left."""
        ...

    def __mul__(self, other: Self | float, /) -> Self:
        """Return the product."""
        ...

    def __rmul__(self, other: float, /) -> Self:
        """Return the product with a float on the left."""
        ...

    def __neg__(self) -> Self:
        """Return the negation."""
        ...
