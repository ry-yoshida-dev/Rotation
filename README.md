# Rotation

## Overview

`rotation` is a Python package for 3D rotations in SO(3) as immutable matrices, rotation vectors, and unit quaternions, single or batched. Every representation converts into every other and shares one set of operations: composition with `@`, inverse, powers, interpolation, applying to vectors and its derivatives, angles, random sampling, means, and estimation from vector correspondences. Results are accurate to a few ulps at every angle, and plain NumPy arrays are available in every form for other libraries. Coordinate handedness and Euler angles are out of scope.

| Representation | Single | Batch | Stored value of one rotation |
| --- | --- | --- | --- |
| Rotation matrix | `RotationMatrix` | `RotationMatrices` | (3, 3) matrix in SO(3) |
| Rotation vector (axis–angle) | `RotationVector` | `RotationVectors` | (3,) vector, axis scaled by the angle |
| Unit quaternion | `Quaternion` | `Quaternions` | (4,) components in the order of its `QuaternionFormat`, `[w, x, y, z]` or `[x, y, z, w]` |

Where several methods solve the same problem, an Enum selects one; the defaults are listed first.

| Choice | Enum | Members |
| --- | --- | --- |
| Distance a mean measures | `RotationDistance` | `CHORDAL`, `GEODESIC` |
| Norm a mean minimizes | `ResidualNorm` | `L2`, `L1` (median, robust to outliers) |
| Nearest rotation to a matrix or to vector correspondences | `NearestRotationSolver` | `SVD` (Kabsch), `QUATERNION` (Horn) |
| Perturbation for derivatives | `Perturbation` | `LEFT` (`exp(δ) R`), `RIGHT` (`R exp(δ)`), `ROTATION_VECTOR` (`exp(ω + δ)`) |

## Installation

From the project root:

```bash
pip install -e .
```

## Usage

```python
import numpy as np

from rotation import Quaternion, QuaternionFormat, RotationMatrix, RotationVector

quarter_turn = RotationVector.from_axis_angle(axis=[0.0, 0.0, 1.0], angle=np.pi / 2)
matrix = RotationMatrix.from_rotation(quarter_turn)
print(matrix.apply([1.0, 0.0, 0.0]))  # [0.0, 1.0, 0.0]

half_turn = matrix @ quarter_turn  # composes across representations
print(half_turn.angle)  # 3.14159...
print((matrix**0.5).angle_to(matrix))  # 0.78539...
print(matrix.slerp(half_turn, 0.5).angle)  # 2.35619...

quaternion = Quaternion.from_rotation(matrix, format=QuaternionFormat.XYZW)
print(quaternion.value)  # [0.0, 0.0, 0.707..., 0.707...], stored scalar last
print(matrix.wxyz)  # [0.707..., 0.0, 0.0, 0.707...], from any representation
print(quaternion.inverse.is_close(matrix.inverse))  # True
```

Batches broadcast a single rotation and pair two batches element by element:

```python
from rotation import Quaternions, ResidualNorm, RotationDistance, RotationVectors

turns = RotationVectors.from_axes_angles(axes=np.eye(3), angles=[0.1, 0.2, 0.3])
quaternions = Quaternions.from_rotation(turns)
print((quaternions @ matrix).angles_to(turns))  # [1.5707..., 1.5707..., 1.5707...]
print(quaternions.apply(np.eye(3)).shape)  # (3, 3), one vector per rotation
print(quaternions[0])  # Quaternion(...)
print(quaternions.mean().angle)  # 0.124...
median = quaternions.mean(distance=RotationDistance.GEODESIC, norm=ResidualNorm.L1)
print(median.angle)  # 0.0985..., the median
print(quaternions.rotation_vector.shape)  # (3, 3), plain arrays for other libraries
```

Estimate the rotation between corresponding vectors:

```python
from rotation import NearestRotationSolver

generator = np.random.default_rng(0)
truth = RotationMatrix.random(generator)
sources = generator.standard_normal((10, 3))
estimate = RotationMatrix.align_vectors(sources, truth.apply(sources))
print(estimate.is_close(truth))  # True
horn = Quaternion.align_vectors(
    sources, truth.apply(sources), solver=NearestRotationSolver.QUATERNION
)
print(horn.is_close(truth))  # True
print(RotationMatrix.between_vectors([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]).rotation_vector)
# [0.0, -1.5707..., 0.0], the smallest rotation between two directions
```

Derivatives for least squares, and the exponential map on raw arrays:

```python
from rotation import ExponentialMap, Perturbation

points = generator.standard_normal((5, 3))
print(truth.apply_jacobian(points, Perturbation.LEFT).shape)  # (5, 3, 3), d(R p)/dδ
steps = 1e-3 * generator.standard_normal((4, 3))
print(ExponentialMap.to_matrices(steps).shape)  # (4, 3, 3), Rodrigues on any stack
print(ExponentialMap.left_jacobians(steps).shape)  # (4, 3, 3)
print(RotationVector(value=steps[0]).inverse_right_jacobian.shape)  # (3, 3)
```
