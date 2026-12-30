# estimation

## Overview

Estimators of one rotation from many: means of a set of rotations under a selectable distance and norm, and the rotation that best aligns vector correspondences (Wahba's problem). The rotation classes expose them as `mean` and `align_vectors`.

## Components

| Component | Description |
|-----------|-------------|
| [rotation_distance.py](./rotation_distance.py) | `RotationDistance`, the distance between rotations a mean measures residuals with. |
| [residual_norm.py](./residual_norm.py) | `ResidualNorm`, how a mean sums those residuals. |
| [rotation_averager.py](./rotation_averager.py) | `RotationAverager`, the abstract estimator of a mean rotation. |
| [rotation_averagers](./rotation_averagers/README.md) | Chordal and geodesic averagers under the L2 and L1 norms. |
| [tangent_space_refiner.py](./tangent_space_refiner.py) | `TangentSpaceRefiner`, the fixed-point refinement in the tangent space of the Karcher mean, whose steps the median shares. |
| [median_refiner.py](./median_refiner.py) | `MedianRefiner`, the median of rotations by Weiszfeld and Newton steps, exact when it is one of the rotations. |
| [radial_profile.py](./radial_profile.py) | `RadialProfile`, a distance as a function of the relative angle, with the derivatives the median needs. |
| [convergence_criteria.py](./convergence_criteria.py) | `ConvergenceCriteria`, when an iterative estimate stops. |
| [vector_aligner.py](./vector_aligner.py) | `VectorAligner`, batched solutions of Wahba's problem, including collinear configurations. |
