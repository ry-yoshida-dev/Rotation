# _polynomial

## Overview

Private machinery for the quaternion kernels: polynomial formulas written once, which evaluate on Python floats for one rotation and on NumPy stacks for many.

## Components

| Component | Description |
|-----------|-------------|
| [ring_element.py](./ring_element.py) | `RingElement`, the arithmetic the formulas need, which floats and float arrays both provide. |
| [quaternion_polynomials.py](./quaternion_polynomials.py) | `QuaternionPolynomials`, the polynomial formulas of quaternion arithmetic. |
| [bilinear_map.py](./bilinear_map.py) | `BilinearMap`, a bilinear formula evaluated on stacks of pairs. |
| [quadratic_map.py](./quadratic_map.py) | `QuadraticMap`, a quadratic formula evaluated on stacks. |
