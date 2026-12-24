from collections.abc import Sequence

from .ring_element import RingElement


class QuaternionPolynomials:
    """
    The polynomial formulas of quaternion arithmetic, the single definition both evaluation paths share.

    Each formula takes the components ``[w, x, y, z]`` of scalar-first quaternions
    as a sequence of ring elements: Python floats for one rotation, or one array per
    component for a stack. ``BilinearMap`` and ``QuadraticMap`` also derive their
    coefficient tensors from these formulas.
    """

    @staticmethod
    def product[T: RingElement](
        left: Sequence[T], right: Sequence[T]
    ) -> tuple[T, T, T, T]:
        """
        Return the Hamilton product ``left ⊗ right``, the rotation applying ``right`` first.

        Parameters
        ----------
        left : Sequence[RingElement]
            Components of the left quaternion.
        right : Sequence[RingElement]
            Components of the right quaternion.
        """
        lw, lx, ly, lz = left
        rw, rx, ry, rz = right
        return (
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        )

    @staticmethod
    def relative_product[T: RingElement](
        left: Sequence[T], right: Sequence[T]
    ) -> tuple[T, T, T, T]:
        """
        Return ``conj(left) ⊗ right``, the rotation from ``left`` to ``right`` for unit quaternions.

        Parameters
        ----------
        left : Sequence[RingElement]
            Components of the quaternion that is conjugated.
        right : Sequence[RingElement]
            Components of the right quaternion.
        """
        lw, lx, ly, lz = left
        rw, rx, ry, rz = right
        return (
            lw * rw + lx * rx + ly * ry + lz * rz,
            lw * rx - lx * rw - ly * rz + lz * ry,
            lw * ry + lx * rz - ly * rw - lz * rx,
            lw * rz - lx * ry + ly * rx - lz * rw,
        )

    @staticmethod
    def scaled_matrix[T: RingElement](
        quaternion: Sequence[T],
    ) -> tuple[T, T, T, T, T, T, T, T, T, T]:
        """
        Return the rotation matrix entries times ``|q|²`` in row-major order, followed by ``|q|²``.

        The entries are homogeneous quadratics, so dividing them by the last value
        gives the rotation matrix of any non-zero quaternion, and unit quaternions
        need no division.

        Parameters
        ----------
        quaternion : Sequence[RingElement]
            Components of the quaternion.
        """
        w, x, y, z = quaternion
        ww, xx, yy, zz = w * w, x * x, y * y, z * z
        xy, xz, yz = x * y, x * z, y * z
        wx, wy, wz = w * x, w * y, w * z
        return (
            ww + xx - yy - zz,
            2.0 * (xy - wz),
            2.0 * (xz + wy),
            2.0 * (xy + wz),
            ww - xx + yy - zz,
            2.0 * (yz - wx),
            2.0 * (xz - wy),
            2.0 * (yz + wx),
            ww - xx - yy + zz,
            ww + xx + yy + zz,
        )

    @staticmethod
    def matrix_products[T: RingElement](
        entries: Sequence[T],
    ) -> tuple[T, T, T, T, T, T, T, T, T, T]:
        """
        Return the ten distinct products ``4 q_i q_j`` of a rotation matrix's quaternion, which are linear in its entries.

        The order is ``ww, xx, yy, zz, wx, wy, wz, xy, xz, yz``. Shepperd's method
        divides the row of the largest square by its square root.

        Parameters
        ----------
        entries : Sequence[RingElement]
            The nine matrix entries in row-major order.
        """
        m00, m01, m02, m10, m11, m12, m20, m21, m22 = entries
        trace = m00 + m11 + m22
        complement = 1.0 - trace
        return (
            1.0 + trace,
            complement + 2.0 * m00,
            complement + 2.0 * m11,
            complement + 2.0 * m22,
            m21 - m12,
            m02 - m20,
            m10 - m01,
            m01 + m10,
            m02 + m20,
            m12 + m21,
        )
