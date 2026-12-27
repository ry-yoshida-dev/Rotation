from math import factorial
from typing import ClassVar

import numpy as np
from array_type import FloatArray


class RodriguesCoefficients:
    """
    Scalar functions of the rotation angle that appear in Rodrigues-type formulas.

    Every function takes angles with any shape and returns float64 values with the
    same shape, accurate to a few ulps over the whole range, including at and near zero.
    Ratios that are well conditioned, such as ``sin(θ) / θ``, are evaluated directly
    with their limit substituted at zero. Ratios that suffer cancellation, such as
    ``(θ - sin θ) / θ³``, switch to a Taylor series below an angle where the series
    converges to full precision and the direct formula has lost at most a few ulps.
    """

    _REMAINDER_SERIES_LIMIT: ClassVar[float] = 1.0
    # (θ - sin θ) / θ³ = Σ (-1)^k θ^(2k) / (2k + 3)!, whose terms fall below 1e-18 at θ = 1.
    _REMAINDER_SERIES: ClassVar[tuple[float, ...]] = tuple(
        (-1.0) ** k / factorial(2 * k + 3) for k in range(10)
    )
    _COTANGENT_SERIES_LIMIT: ClassVar[float] = 2.0
    # (1 - (θ/2) cot(θ/2)) / θ² = Σ |B_2n| θ^(2n - 2) / (2n)!, with Bernoulli numbers B_2n.
    # Successive terms shrink by (θ / 2π)², so 17 terms reach full precision at θ = 2.
    _COTANGENT_SERIES: ClassVar[tuple[float, ...]] = (
        0.08333333333333333,
        0.001388888888888889,
        3.306878306878307e-05,
        8.267195767195768e-07,
        2.08767569878681e-08,
        5.284190138687493e-10,
        1.3382536530684679e-11,
        3.3896802963225827e-13,
        8.586062056277845e-15,
        2.174868698558062e-16,
        5.5090028283602295e-18,
        1.3954464685812522e-19,
        3.534707039629467e-21,
        8.953517427037546e-23,
        2.267952452337683e-24,
        5.744790668872202e-26,
        1.455172475614865e-27,
    )

    @staticmethod
    def sine_ratio(angles: FloatArray) -> FloatArray:
        """
        Return ``sin(θ) / θ``, which is 1 at zero.

        Parameters
        ----------
        angles : FloatArray
            Angles θ in radians with any shape.
        """
        angles = np.asarray(angles, dtype=np.float64)
        return RodriguesCoefficients._ratio(np.sin(angles), angles, 1.0)

    @staticmethod
    def half_sine_ratio(angles: FloatArray) -> FloatArray:
        """
        Return ``sin(θ / 2) / θ``, the factor from a rotation vector to a quaternion's vector part.

        It is 1/2 at zero.

        Parameters
        ----------
        angles : FloatArray
            Angles θ in radians with any shape.
        """
        angles = np.asarray(angles, dtype=np.float64)
        return RodriguesCoefficients._ratio(np.sin(0.5 * angles), angles, 0.5)

    @staticmethod
    def cosine_ratio(angles: FloatArray) -> FloatArray:
        """
        Return ``(1 - cos θ) / θ²``, which is 1/2 at zero.

        It is evaluated as ``2 (sin(θ / 2) / θ)²``, which has no cancellation.

        Parameters
        ----------
        angles : FloatArray
            Angles θ in radians with any shape.
        """
        half_ratio = RodriguesCoefficients.half_sine_ratio(angles)
        return 2.0 * half_ratio * half_ratio

    @staticmethod
    def sine_remainder_ratio(angles: FloatArray) -> FloatArray:
        """
        Return ``(θ - sin θ) / θ³``, which is 1/6 at zero.

        Parameters
        ----------
        angles : FloatArray
            Angles θ in radians with any shape.
        """
        angles = np.asarray(angles, dtype=np.float64)
        squares = angles * angles
        is_series = np.abs(angles) < RodriguesCoefficients._REMAINDER_SERIES_LIMIT
        series = RodriguesCoefficients._horner(
            RodriguesCoefficients._REMAINDER_SERIES, squares
        )
        safe = np.where(is_series, 1.0, angles)
        direct = (safe - np.sin(safe)) / (safe * safe * safe)
        return np.where(is_series, series, direct)

    @staticmethod
    def cotangent_ratio(angles: FloatArray) -> FloatArray:
        """
        Return ``(1 - (θ / 2) cot(θ / 2)) / θ²``, which is 1/12 at zero.

        It is the coefficient of ``[ω]×²`` in the inverse Jacobians of the exponential
        map, and diverges at nonzero multiples of 2π.

        Parameters
        ----------
        angles : FloatArray
            Angles θ in radians with any shape.
        """
        angles = np.asarray(angles, dtype=np.float64)
        squares = angles * angles
        is_series = np.abs(angles) < RodriguesCoefficients._COTANGENT_SERIES_LIMIT
        series = RodriguesCoefficients._horner(
            RodriguesCoefficients._COTANGENT_SERIES, squares
        )
        safe = np.where(is_series, 1.0, angles)
        half = 0.5 * safe
        with np.errstate(divide="ignore", invalid="ignore"):
            direct = (1.0 - half * np.cos(half) / np.sin(half)) / (safe * safe)
        return np.where(is_series, series, direct)

    @staticmethod
    def _ratio(numerators: FloatArray, angles: FloatArray, limit: float) -> FloatArray:
        is_zero = np.abs(angles) <= 0.0
        return np.where(is_zero, limit, numerators / np.where(is_zero, 1.0, angles))

    @staticmethod
    def _horner(coefficients: tuple[float, ...], variable: FloatArray) -> FloatArray:
        result = np.full_like(variable, coefficients[-1])
        for coefficient in coefficients[-2::-1]:
            result = result * variable + coefficient
        return result
