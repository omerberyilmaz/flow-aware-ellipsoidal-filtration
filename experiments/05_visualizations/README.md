# Experiment 5 — Method Visualizations

## Overview

This notebook produces **static and animated visualizations** of the core methods used across experiments. These are designed to be self-explanatory for a thesis presentation or jury.

## Contents

| Visualization | Description | Output |
|---|---|---|
| Filtration growth (Rips) | Neighborhoods growing with scale ε | GIF |
| Filtration growth (Fermat) | Fermat distance neighborhoods growing | GIF |
| Filtration growth (Ellipsoidal) | Ellipsoidal neighborhoods growing | GIF |
| Persistence diagram explained | Birth/death annotation on a diagram | PNG |
| Delay embedding | 1D signal → 3D phase space reconstruction | PNG / GIF |
| Recurrence section | Poincaré section crossing animation | GIF |

## GIF Parameters

| Parameter | Description | Default |
|---|---|---|
| `n_frames` | Number of animation frames | `30` |
| `fps` | Frames per second | `10` |
| `scale_min` | Minimum filtration scale | `0.0` |
| `scale_max` | Maximum filtration scale | `2.0` |
| `dpi` | Output resolution | `120` |

## Results

All outputs are saved in [`results/`](results/).

## How to Run

```bash
jupyter notebook experiment.ipynb
```
