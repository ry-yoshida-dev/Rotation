# rotation

## Overview

Immutable rotations in SO(3) as matrices, rotation vectors, and quaternions, single or batched, with the operations they share. Array accessors are read-only. Compare rotations with `is_close`.

## Components

| Component | Description |
|-----------|-------------|
| [representation.py](./representation.py) | `RotationRepresentation`, the operations every representation shares: array forms, inverse, powers, applying to vectors, and its derivatives. |
| [single.py](./single.py) | `SingleRotation`, one rotation: conversion, identity, random sampling, vector alignment, shortest arcs, composition, angles, interpolation, and comparison. |
| [batch.py](./batch.py) | `BatchRotation`, N rotations: the same operations vectorized, plus means, indexing, and iteration. |
| [arithmetic.py](./arithmetic.py) | `RotationArithmetic`, the closed-form arithmetic of one representation's arrays, shared by its single and batch classes. |
| [array_form.py](./array_form.py) | `ArrayForm`, the array forms a rotation can take. |
| [validation.py](./validation.py) | `InputValidation`, checks of caller-supplied arrays and scalars. |
| [perturbation.py](./perturbation.py) | `Perturbation`, how a small vector perturbs a rotation for derivatives. |
| [matrix](./matrix/README.md) | Rotation matrices. |
| [vector](./vector/README.md) | Rotation vectors (axis–angle) and the Jacobians of the exponential map at them. |
| [quaternion](./quaternion/README.md) | Unit quaternions and their component order. |
| [algebra](./algebra/README.md) | Array-level kernels of SO(3): exponential map, quaternions, matrix checks and nearest rotations, shortest arcs. |
| [_polynomial](./_polynomial/README.md) | Private polynomial formulas shared by floats and arrays, and their evaluation on stacks. |
| [estimation](./estimation/README.md) | Rotation means and vector alignment. |
| [types.py](./types.py) | `FloatArray` and `BoolArray`, re-exported from `array_type`. |
| [vector_products.py](./vector_products.py) | Typed products, norms, and directions of vectors along the last axis. |
| [readonly_array.py](./readonly_array.py) | Read-only copies and views, which the rotation classes store. |
| [evaluation_path.py](./evaluation_path.py) | Choice between Python floats, one stack, and chunks when a kernel evaluates its input. |
