# estimation

## Overview

Estimators of one rotation from many: the chordal mean of a set of rotations, and the rotation that best aligns vector correspondences (Wahba's problem). The rotation classes expose them as `mean` and `align_vectors`.

## Components

| Component | Description |
|-----------|-------------|
| [rotation_averager.py](./rotation_averager.py) | `RotationAverager`, the abstract estimator of a mean rotation. |
| [rotation_averagers](./rotation_averagers/README.md) | The chordal L2 averager. |
| [vector_alignment.py](./vector_alignment.py) | `VectorAlignment`, solutions of Wahba's problem, including collinear configurations. |
