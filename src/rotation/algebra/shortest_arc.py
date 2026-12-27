import math

import numpy as np
from array_type import FloatArray

from ..evaluation_path import float_list, is_single
from ..vector_products import cross_products, dot_products, unit_vectors, vector_norms

_OPPOSITE_TOLERANCE = 8.0 * float(np.finfo(np.float64).eps)
"""Sine of the angle below which obtuse directions count as opposite, the rounding of their normalization."""


class ShortestArc:
    """
    The smallest rotation that turns one direction into another.

    Every method takes stacks of vectors with shape (..., 3), broadcasts them against
    each other like NumPy, and works on all of them at once, in float64 whatever the
    input's dtype.
    """

    @staticmethod
    def to_wxyz(sources: FloatArray, targets: FloatArray) -> FloatArray:
        """
        Return the unit quaternion of the smallest rotation turning each source direction into its target direction.

        For unit vectors ``s`` and ``t`` at the angle ``θ``, the scalar part is
        ``cos(θ/2) = |s + t| / 2`` and the vector part is ``sin(θ/2)`` along
        ``s × t``. The cross product is evaluated as ``s × (t - s)``, or as
        ``s × (t + s)`` for obtuse angles. Those differences are exact near 0 and π,
        so the axis stays perpendicular to both directions and the rotation turns
        ``s`` into ``t`` to a few ulps at every angle, where ``s × t`` itself loses
        the axis near opposite directions. For directions opposite up to rounding,
        where every axis perpendicular to the source is optimal, the axis is
        perpendicular to the source and to the coordinate axis along which the
        source has its smallest component. Pairs with a zero vector give the
        identity.

        Parameters
        ----------
        sources : FloatArray
            Directions before the rotation with shape (..., 3), of any length.
        targets : FloatArray
            Directions after the rotation with shape (..., 3), of any length.

        Returns
        -------
        FloatArray
            Unit quaternions ``[w, x, y, z]`` with shape (..., 4).
        """
        if is_single(sources, 1) and is_single(targets, 1):
            quaternion = ShortestArc._to_wxyz_one(
                float_list(sources), float_list(targets)
            )
            shape = sources.shape if sources.ndim >= targets.ndim else targets.shape
            return quaternion.reshape(shape[:-1] + (4,))
        starts, ends = np.broadcast_arrays(
            unit_vectors(np.asarray(sources, dtype=np.float64)),
            unit_vectors(np.asarray(targets, dtype=np.float64)),
        )
        sums = starts + ends
        differences = ends - starts
        is_obtuse = dot_products(starts, ends) < 0.0
        crosses = cross_products(
            starts, np.where(is_obtuse[..., np.newaxis], sums, differences)
        )
        sines = vector_norms(crosses)
        is_opposite = is_obtuse & (sines <= _OPPOSITE_TOLERANCE)
        # A perpendicular axis for opposite directions.
        basis = np.eye(3)[np.argmin(np.abs(starts), axis=-1)]
        axes = np.where(
            is_opposite[..., np.newaxis], cross_products(starts, basis), crosses
        )
        # |s + t| = 2 cos(θ/2) and |t - s| = 2 sin(θ/2), and |s × t| = sin θ. Acute
        # angles divide by |s + t| ≥ √2, which needs no special case at zero.
        sum_norms = vector_norms(sums)
        ratios = np.where(
            is_obtuse,
            0.5
            * vector_norms(differences)
            / np.where(is_obtuse, vector_norms(axes), 1.0),
            1.0 / np.where(is_obtuse | (sum_norms <= 0.0), 1.0, sum_norms),
        )
        quaternions = np.empty((*starts.shape[:-1], 4), dtype=np.float64)
        quaternions[..., 0] = np.where(is_opposite, 0.0, 0.5 * sum_norms)
        quaternions[..., 1:] = ratios[..., np.newaxis] * axes
        is_undirected = ~(np.any(starts, axis=-1) & np.any(ends, axis=-1))
        quaternions[is_undirected] = (1.0, 0.0, 0.0, 0.0)
        return quaternions

    @staticmethod
    def _to_wxyz_one(source: list[float], target: list[float]) -> FloatArray:
        """Return the quaternion of the shortest arc for one pair, computed with floats."""
        if not all(map(math.isfinite, (*source, *target))):
            return np.full(4, math.nan)
        source_length = max(map(abs, source))
        target_length = max(map(abs, target))
        if source_length <= 0.0 or target_length <= 0.0:
            return np.array((1.0, 0.0, 0.0, 0.0))
        # The same operations, in the same order, as the evaluation of a stack.
        sx, sy, sz = ShortestArc._unit([entry / source_length for entry in source])
        tx, ty, tz = ShortestArc._unit([entry / target_length for entry in target])
        mx, my, mz = sx + tx, sy + ty, sz + tz
        dx, dy, dz = tx - sx, ty - sy, tz - sz
        sum_norm = math.sqrt(mx * mx + my * my + mz * mz)
        if sx * tx + sy * ty + sz * tz >= 0.0:
            ratio = 1.0 / sum_norm
            return np.array(
                (
                    0.5 * sum_norm,
                    ratio * (sy * dz - sz * dy),
                    ratio * (sz * dx - sx * dz),
                    ratio * (sx * dy - sy * dx),
                )
            )
        ax, ay, az = sy * mz - sz * my, sz * mx - sx * mz, sx * my - sy * mx
        scalar = 0.5 * sum_norm
        norm = math.sqrt(ax * ax + ay * ay + az * az)
        if norm <= _OPPOSITE_TOLERANCE:
            # Opposite: turn about the axis perpendicular to the source and to the
            # coordinate axis along which the source has its smallest component.
            components = (abs(sx), abs(sy), abs(sz))
            basis = [0.0, 0.0, 0.0]
            basis[components.index(min(components))] = 1.0
            bx, by, bz = basis
            ax, ay, az = sy * bz - sz * by, sz * bx - sx * bz, sx * by - sy * bx
            scalar = 0.0
            norm = math.sqrt(ax * ax + ay * ay + az * az)
        ratio = 0.5 * math.sqrt(dx * dx + dy * dy + dz * dz) / norm
        return np.array((scalar, ratio * ax, ratio * ay, ratio * az))

    @staticmethod
    def _unit(vector: list[float]) -> tuple[float, float, float]:
        """Return one non-zero vector divided by its length."""
        x, y, z = vector
        norm = math.sqrt(x * x + y * y + z * z)
        return x / norm, y / norm, z / norm
