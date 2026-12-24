# rotation_averagers

## Overview

Implementations of `RotationAverager`, one per combination of `RotationDistance` and `ResidualNorm`.

## Components

| Component | Description |
|-----------|-------------|
| [chordal_l2.py](./chordal_l2.py) | `ChordalL2RotationAverager`, the closed-form chordal mean. |
| [chordal_l1.py](./chordal_l1.py) | `ChordalL1RotationAverager`, the chordal median. |
| [geodesic_l2.py](./geodesic_l2.py) | `GeodesicL2RotationAverager`, the Karcher mean. |
| [geodesic_l1.py](./geodesic_l1.py) | `GeodesicL1RotationAverager`, the geodesic median by Weiszfeld's algorithm. |
