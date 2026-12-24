from enum import Enum


class Perturbation(Enum):
    """
    How a small 3-vector ``δ`` perturbs a rotation ``R = exp(ω)``, for derivatives with respect to ``δ``.

    The members are the three alternative maps ``δ ↦ R(δ)`` with ``R(0) = R``, the
    single choice a derivative with respect to ``δ`` depends on: composing with
    ``exp(δ)`` on either side, or adding ``δ`` to the rotation vector.

    Attributes
    ----------
    LEFT : Perturbation
        ``exp(δ) R``: ``δ`` is a rotation vector in the frame after the rotation, such
        as the world frame of a camera-to-world rotation. The default, and the
        increment that bundle adjustment applies on the left of the rotation.
    RIGHT : Perturbation
        ``R exp(δ)``: ``δ`` is a rotation vector in the frame before the rotation,
        such as the body frame. The convention of on-manifold optimization libraries
        that perturb locally, such as GTSAM.
    ROTATION_VECTOR : Perturbation
        ``exp(ω + δ)``: ``δ`` is added to the rotation vector itself, for rotations
        parameterized by their rotation vector, such as in a least-squares solver
        that updates the parameters additively. The derivative involves the left
        Jacobian of the exponential map, which is singular at angles of 2π.
    """

    LEFT = "left"
    RIGHT = "right"
    ROTATION_VECTOR = "rotation_vector"

    @property
    def is_group_perturbation(self) -> bool:
        """
        Whether ``δ`` acts by composition with the rotation, rather than through its parameters.

        Returns
        -------
        bool
            ``False`` only for ROTATION_VECTOR.
        """
        return self is not Perturbation.ROTATION_VECTOR
