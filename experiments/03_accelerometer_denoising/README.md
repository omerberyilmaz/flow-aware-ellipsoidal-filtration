# Experiment 3 — 3D Accelerometer Denoising

Applies spherical and ellipsoidal neighbourhood filtering to a segment of real 3D accelerometer data. Filtering scales are derived from the H1 persistence diagram of the point cloud — no manual threshold is set.

## Data

**Dataset:** https://zenodo.org/records/3518415  
**File:** `Subject 6_10_cycling/Subject 6/Subject 6 cycling 1.csv`  
**Segment:** `acc[3000:4000]` — 1000 samples loaded with `skiprows=18, sensor=0`

Download the CSV from Zenodo, place it in `data/raw/`, and update `Path` in the notebook accordingly.

## Parameters

| Parameter | Value |
|---|---|
| Segment | `[3000:4000]` |
| Ellipsoidal filtration | `N=3, K=None, resolution=20, max_edge_length=20` |
| Vietoris–Rips filtration | `max_edge_length=10` |

## How to Run

```bash
jupyter notebook experiment.ipynb
```

Figures are saved to `figures/AccelerometerDenoising/Cycling/`.
