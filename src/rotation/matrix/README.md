# matrix

## Overview

Rotations stored as 3×3 matrices in SO(3), in the column-vector convention `v_new = R @ v`. Construction rejects matrices that are not rotations; approximate matrices are fitted to the nearest rotation or orthonormalized column by column.

## Components

| Component | Description |
|-----------|-------------|
| [single.py](./single.py) | `RotationMatrix`, one rotation matrix. |
| [batch.py](./batch.py) | `RotationMatrices`, N rotation matrices. |
| [arithmetic.py](./arithmetic.py) | `MatrixArithmetic`, composition by matrix products and inversion by transposition. |
| [special_orthogonal.py](./special_orthogonal.py) | `SpecialOrthogonalMatrix`, re-exported from `algebra`. |
| [protocol.py](./protocol.py) | Structural type of rotation matrix containers. |

## Examples

```python
import numpy as np

from rotation.matrix import RotationMatrix

noisy = np.eye(3) + 1e-3 * np.random.default_rng(0).standard_normal((3, 3))
fitted = RotationMatrix.from_approximate_matrix_by_svd(noisy)  # the nearest rotation
print(fitted.z_axis)
upright = RotationMatrix.from_approximate_matrix_by_qr(noisy)
print(upright.x_axis)  # the first column of noisy, normalized
```
