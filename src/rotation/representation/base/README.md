# base

## Overview

The operations shared by rotation matrices, rotation vectors, and quaternions. Each representation derives its single and batch class from here and supplies its own arithmetic.

## Components

| Component | Description |
|-----------|-------------|
| [representation.py](./representation.py) | `RotationRepresentation`, the operations every representation shares: array forms, inverse, powers, applying to vectors, and its derivatives. |
| [single.py](./single.py) | `SingleRotation`, one rotation: conversion, identity, random sampling, vector alignment, shortest arcs, composition, angles, interpolation, and comparison. |
| [batch.py](./batch.py) | `BatchRotation`, N rotations: the same operations vectorized, plus means, indexing, and iteration. |
| [arithmetic.py](./arithmetic.py) | `RotationArithmetic`, the closed-form arithmetic of one representation's arrays, shared by its single and batch classes. |
| [array_form.py](./array_form.py) | `ArrayForm`, the array forms a rotation can take. |
| [perturbation.py](./perturbation.py) | `Perturbation`, how a small vector perturbs a rotation for derivatives. |
| [input_validator.py](./input_validator.py) | `InputValidator`, checks of caller-supplied arrays and scalars. |
| [readonly_array.py](./readonly_array.py) | Read-only copies and views, which the rotation classes store. |
