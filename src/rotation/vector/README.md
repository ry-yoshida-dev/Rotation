# vector

## Overview

Rotations stored as rotation vectors (axis–angle): the direction is the rotation axis and the length is the angle in radians. They also expose the left and right Jacobians of the exponential map at the vector, and their closed-form inverses.

## Components

| Component | Description |
|-----------|-------------|
| [single.py](./single.py) | `RotationVector`, one rotation vector. |
| [batch.py](./batch.py) | `RotationVectors`, N rotation vectors. |
| [arithmetic.py](./arithmetic.py) | `RotationVectorArithmetic`, operations that reduce results to lengths in [0, π]. |
| [skew_symmetric.py](./skew_symmetric.py) | `SkewSymmetricMatrix`, re-exported from `algebra`. |
| [protocol.py](./protocol.py) | Structural type of rotation vector containers. |

## Examples

```python
import numpy as np

from rotation.vector import RotationVector

vector = RotationVector.from_axis_angle(axis=[1.0, 0.0, 0.0], angle=np.pi / 4)
print(vector.angle)  # 0.785398...
print(vector.axis)  # [1.0, 0.0, 0.0]
print(vector.skew_matrix @ [0.0, 1.0, 0.0])  # ω × (0, 1, 0) = [0.0, 0.0, 0.785...]
print(vector.left_jacobian @ vector.inverse_left_jacobian)  # the identity
```
