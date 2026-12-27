# algebra

## Overview

Closed-form kernels of SO(3) on raw NumPy stacks of shape (..., 3), (..., 4), or (..., 3, 3). They evaluate in float64 whatever the input's dtype, and do not validate their inputs; the rotation classes do.

## Components

| Component | Description |
|-----------|-------------|
| [exponential_map.py](./exponential_map.py) | `ExponentialMap`, the exponential and logarithm between rotation vectors, matrices, and quaternions, and the left and right Jacobians with their inverses. |
| [rodrigues_coefficients.py](./rodrigues_coefficients.py) | `RodriguesCoefficients`, the angle-dependent coefficients of those formulas, free of cancellation near zero. |
| [unit_quaternion_algebra.py](./unit_quaternion_algebra.py) | `UnitQuaternionAlgebra`, Hamilton products, conversions to and from matrices, angles, and Davenport's eigenvector solution. |
| [special_orthogonal_algebra.py](./special_orthogonal_algebra.py) | `SpecialOrthogonalAlgebra`, validation, determinants, angles, and the nearest rotations to approximate matrices. |
| [nearest_rotation_solver.py](./nearest_rotation_solver.py) | `NearestRotationSolver`, the solvers of the nearest rotation to a matrix. |
| [shortest_arc.py](./shortest_arc.py) | `ShortestArc`, the smallest rotation between two directions. |
| [skew_symmetric_converter.py](./skew_symmetric_converter.py) | `SkewSymmetricConverter`, the hat and vee maps. |
| [vector_products.py](./vector_products.py) | Typed products, norms, and directions of vectors along the last axis. |
| [evaluation_path.py](./evaluation_path.py) | Choice between Python floats, one stack, and chunks when a kernel evaluates its input. |
| [polynomial](./polynomial/README.md) | Internal polynomial formulas shared by floats and arrays, and their evaluation on stacks. |

## Examples

```python
import numpy as np

from rotation.algebra import ExponentialMap, UnitQuaternionAlgebra

steps = np.array([[1e-9, 0.0, 0.0], [0.0, 0.0, np.pi]])
matrices = ExponentialMap.to_matrices(steps)
print(ExponentialMap.from_matrices(matrices))  # both steps, to the last digit
print(
    UnitQuaternionAlgebra.from_matrices(matrices)
)  # [[1.0, 5e-10, 0, 0], [6e-17, 0, 0, 1.0]]
```
