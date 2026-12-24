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
| [tangent_iteration.py](./tangent_iteration.py) | `TangentIteration`, the fixed-point refinement in the tangent space that the geodesic averagers share. |
| [convergence_criteria.py](./convergence_criteria.py) | `ConvergenceCriteria`, when an iterative estimate stops. |
| [vector_alignment.py](./vector_alignment.py) | `VectorAlignment`, batched solutions of Wahba's problem, including collinear configurations. |
