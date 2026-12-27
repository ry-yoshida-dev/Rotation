import math

import numpy as np
from array_type import FloatArray

from ..evaluation_path import float_list, is_single
from ..vector_products import cross_products, dot_products, vector_norms


class ShortestArc:
    """
    The smallest rotation that turns one direction into another.

    Every method takes stacks of vectors with shape (..., 3), broadcasts them against
    each other like NumPy, and works on all of them at once.
    """

    @staticmethod
    def to_wxyz(sources: FloatArray, targets: FloatArray) -> FloatArray:
        """
        Return the unit quaternion of the smallest rotation turning each source direction into its target direction.

        The rotation is about ``s × t`` by ``atan2(|s × t|, s · t)``, which is accurate
        to a few ulps at every angle, unlike the common ``[1 + s · t, s × t]``
        normalized, which loses the axis near opposite directions. For exactly
        opposite directions, where every axis perpendicular to the source is
        optimal, the axis is perpendicular to the source and to the coordinate axis
        along which the source has its smallest component. Pairs with a zero vector
        give the identity.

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
        crosses = cross_products(sources, targets)
        dots = dot_products(sources, targets)
        sines = vector_norms(crosses)
        is_parallel = sines <= 0.0
        is_opposite = is_parallel & (dots < 0.0)
        # Parallel pairs, including those with a zero vector, turn by exactly zero.
        half_angles = 0.5 * np.arctan2(sines, np.where(is_parallel, 1.0, dots))
        # A perpendicular axis for exactly opposite directions.
        broadcast_sources = np.broadcast_to(sources, crosses.shape)
        smallest = np.argmin(np.abs(broadcast_sources), axis=-1)
        basis = np.eye(3)[smallest]
        perpendicular = cross_products(broadcast_sources, basis)
        perpendicular_norms = vector_norms(perpendicular)
        # The same operations, in the same order, as the evaluation of one pair.
        ratios = np.sin(half_angles) / np.where(is_parallel, 1.0, sines)
        quaternions = np.empty((*crosses.shape[:-1], 4), dtype=np.float64)
        quaternions[..., 0] = np.where(is_opposite, 0.0, np.cos(half_angles))
        quaternions[..., 1:] = np.where(
            is_opposite[..., np.newaxis],
            perpendicular
            / np.where(is_opposite, perpendicular_norms, 1.0)[..., np.newaxis],
            ratios[..., np.newaxis] * crosses,
        )
        return quaternions

    @staticmethod
    def _to_wxyz_one(source: list[float], target: list[float]) -> FloatArray:
        """Return the quaternion of the shortest arc for one pair, computed with floats."""
        sx, sy, sz = source
        tx, ty, tz = target
        cx, cy, cz = sy * tz - sz * ty, sz * tx - sx * tz, sx * ty - sy * tx
        dot = sx * tx + sy * ty + sz * tz
        sine = math.sqrt(cx * cx + cy * cy + cz * cz)
        if not sine <= 0.0:
            half_angle = 0.5 * math.atan2(sine, dot)
            ratio = math.sin(half_angle) / sine
            return np.array((math.cos(half_angle), ratio * cx, ratio * cy, ratio * cz))
        if not dot < 0.0:
            # Parallel, or with a zero vector: no rotation.
            return np.array((1.0, 0.0, 0.0, 0.0))
        # Exactly opposite: turn about the axis perpendicular to the source and to the
        # coordinate axis along which the source has its smallest component.
        smallest = min(range(3), key=lambda index: abs(source[index]))
        basis = [0.0, 0.0, 0.0]
        basis[smallest] = 1.0
        bx, by, bz = basis
        px, py, pz = sy * bz - sz * by, sz * bx - sx * bz, sx * by - sy * bx
        norm = math.sqrt(px * px + py * py + pz * pz)
        return np.array((0.0, px / norm, py / norm, pz / norm))
