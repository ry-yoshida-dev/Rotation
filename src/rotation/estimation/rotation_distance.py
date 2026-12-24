from enum import Enum

from .convergence_criteria import DEFAULT_CONVERGENCE_CRITERIA, ConvergenceCriteria
from .residual_norm import ResidualNorm
from .rotation_averager import RotationAverager
from .rotation_averagers import (
    ChordalL1RotationAverager,
    ChordalL2RotationAverager,
    GeodesicL1RotationAverager,
    GeodesicL2RotationAverager,
)


class RotationDistance(Enum):
    """
    Distance between two rotations that a mean rotation minimizes.

    Attributes
    ----------
    CHORDAL : RotationDistance
        ``|R - R_i|_F = 2√2 sin(θ / 2)``, the distance between the matrices in
        Euclidean space. The squared sum has a closed-form minimizer, the dominant
        eigenvector of ``Σ w_i q_i q_iᵀ``, so it is the fastest. The default; close to
        the geodesic distance for rotations less than about 90° apart.
    GEODESIC : RotationDistance
        ``θ``, the angle of the relative rotation, the intrinsic distance on SO(3).
        Its minimizers are found by iteration in the tangent space.
    """

    CHORDAL = "chordal"
    GEODESIC = "geodesic"

    def create_averager(
        self,
        norm: ResidualNorm = ResidualNorm.L2,
        criteria: ConvergenceCriteria = DEFAULT_CONVERGENCE_CRITERIA,
    ) -> RotationAverager:
        """
        Create the averager that minimizes ``norm`` of this distance to every rotation.

        Parameters
        ----------
        norm : ResidualNorm, default ResidualNorm.L2
            Norm of the distances.
        criteria : ConvergenceCriteria, default ConvergenceCriteria()
            When an iterative averager stops. The chordal L2 mean, in closed form,
            ignores it.
        """
        match self:
            case RotationDistance.CHORDAL:
                match norm:
                    case ResidualNorm.L2:
                        return ChordalL2RotationAverager()
                    case ResidualNorm.L1:
                        return ChordalL1RotationAverager(criteria=criteria)
            case RotationDistance.GEODESIC:
                match norm:
                    case ResidualNorm.L2:
                        return GeodesicL2RotationAverager(criteria=criteria)
                    case ResidualNorm.L1:
                        return GeodesicL1RotationAverager(criteria=criteria)
