# tests

## Overview

Pytest suite for the `rotation` package.

## Components

| Component | Description |
|-----------|-------------|
| [conftest.py](./conftest.py) | Shared fixtures for the identity and a 90° rotation about +Z. |
| [test_types.py](./test_types.py) | Tests for the stored arrays of each container. |
| [test_subclass.py](./test_subclass.py) | Tests for subclasses that add fields to the containers. |
| [test_array_accessors.py](./test_array_accessors.py) | Tests for the raw array accessors every representation shares. |
| [test_single_rotation.py](./test_single_rotation.py) | Tests for the operations every single rotation shares. |
| [test_batch_rotation.py](./test_batch_rotation.py) | Tests for the batch classes. |
| [test_estimation.py](./test_estimation.py) | Tests for random sampling, vector alignment, and mean rotations. |
| [test_alignment.py](./test_alignment.py) | Tests for both vector alignment solvers, degenerate configurations, batched alignment, and shortest arcs. |
| [test_averaging.py](./test_averaging.py) | Tests for the chordal and geodesic means under both norms and their convergence criteria. |
| [test_exponential_map.py](./test_exponential_map.py) | Tests for the exponential map, its logarithm, its Jacobians, their coefficients, and quaternion kernels. |
| [test_derivatives_and_interpolation.py](./test_derivatives_and_interpolation.py) | Tests for derivatives of rotated vectors, rotation vector Jacobians, slerp, powers, and nearest rotations to matrices. |
| [test_evaluation_paths.py](./test_evaluation_paths.py) | Tests that the float, small-stack, and long-stack evaluation paths of the kernels agree, including on edge inputs, and for the containers' cached values. |
| [test_construction_and_inputs.py](./test_construction_and_inputs.py) | Tests that derived rotations skip validation, and for indexing, input checks, alignment at extreme scales, and output memory layout. |
| [test_skew_symmetric_converter.py](./test_skew_symmetric_converter.py) | Tests for the hat and vee maps. |
| [test_rotation_matrix.py](./test_rotation_matrix.py) | Tests for `RotationMatrix`. |
| [test_rotation_vector.py](./test_rotation_vector.py) | Tests for `RotationVector`. |
| [test_quaternion.py](./test_quaternion.py) | Tests for `Quaternion` and `QuaternionFormat`. |
| [test_scipy_reference.py](./test_scipy_reference.py) | Tests of conversions, operations, and Jacobians against SciPy at every angle regime. |
| [test_direction_extremes.py](./test_direction_extremes.py) | Tests for shortest arcs and axes of nearly opposite, tiny, and huge directions. |
| [test_input_dtype.py](./test_input_dtype.py) | Tests that the kernels evaluate in float64 whatever the input's dtype. |
| [test_copies.py](./test_copies.py) | Tests that copied and unpickled rotations stay immutable. |
