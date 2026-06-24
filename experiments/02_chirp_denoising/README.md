# Experiment 02 — Chirp Signal Denoising

## Overview

This experiment benchmarks five signal filters on a 2D chirp point cloud
across SNR levels from 0 dB to 20 dB.

The signal is an elliptic chirp whose frequency sweeps linearly from 1 Hz to
10 Hz, with a Gaussian squeeze at the endpoints that creates a topologically
detectable bottleneck (H1 loop in the persistence diagram).

## Filters

| Filter | Type | Scale parameter |
|---|---|---|
| Moving Average | Classical | fixed window (20 samples) |
| Adaptive Moving Average | Classical | half-period of local dominant frequency |
| KNN Topological | Topological | k = 20 neighbours |
| Spherical Topological | Topological | H1 death scale from Vietoris–Rips filtration |
| Ellipsoidal Topological | Topological | H1 death scale from Ellipsoidal filtration |

## Signal

- **Trajectory:** ellipse `(10 cos θ, 2 sin θ)` with Gaussian y-squeeze
- **Chirp:** θ(t) = 2π (f₀ t + ½ α t²), f₀ = 1 Hz, f₁ = 10 Hz, t ∈ [0, 2 s]
- **Noise:** independent AWGN on x and y at each SNR level

## Running the experiment

```bash
jupyter notebook experiment.ipynb
```

Outputs written to the same directory:
- `results.csv` — RMSE table (SNR × filter)
- `rmse_vs_snr.pdf` — RMSE vs SNR curves
- `filtered_signals_snr{N}.pdf` — signal comparison grids at selected SNRs

## Dependencies

All reusable code lives in `shared/`:

```
shared/filtrations/rips.py             — Vietoris–Rips filtration
shared/filtrations/ellipsoidal.py      — Ellipsoidal filtration
shared/filtrations/persistence.py      — H1 scale extraction from simplex trees
shared/filters/classical_filters.py   — Moving average filters
shared/filters/topological_filters.py — Topological neighbourhood filters
shared/utils/data_processing.py        — Local PCA (used by ellipsoidal filter)
shared/utils/figstyle.py               — Plot style constants
```

## EWT comparison (supplementary)

`ewt_comparison.py` compares Empirical Wavelet Transform denoising against
the Ellipsoidal Topological filter over SNR 0–15 dB.

```bash
pip install ewtpy   # additional dependency
python ewt_comparison.py
```

Figures are written to `figures/ewt_comparison/`.

## References

- Chazal & Michel, *An Introduction to Topological Data Analysis*, 2021
