# rotation

## Overview

Immutable rotations in SO(3) as matrices, rotation vectors, and quaternions, single or batched, with the operations they share. Array accessors are read-only. Compare rotations with `is_close`.

## Components

| Component | Description |
|-----------|-------------|
| [representation](./representation/README.md) | The representations of a rotation: matrix, rotation vector, and quaternion, and what they share. |
| [algebra](./algebra/README.md) | Array-level kernels of SO(3): exponential map, quaternions, matrix checks and nearest rotations, shortest arcs. |
| [estimation](./estimation/README.md) | Rotation means and vector alignment. |
