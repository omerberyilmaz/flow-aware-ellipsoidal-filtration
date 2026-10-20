# Experiment 06 — Sampling density (chirp denoising with n = 250, 500, 750)

## Overview

Repeats the chirp denoising experiment of [Experiment 02](../02_chirp_denoising/)
with $n = 250$, $500$ and $750$ samples over the same two seconds (the frequency
sweeps from 1 Hz to 10 Hz, about 11 cycles). It asks how the number of samples
changes the RMSE of the five filters.

All parameters are given in samples and are the same as in Experiment 02:

| Filter | Parameter |
|---|---|
| Moving Average | window of 20 samples |
| Adaptive Moving Average | window from an FFT-based frequency estimate |
| KNN Topological | k = 20 |
| Spherical Topological | H1 death scale of the Vietoris–Rips filtration |
| Ellipsoidal Topological | tau = 3, H1 death scale of the ellipsoidal filtration (20 scales in (0, 2.5]) |

Because the moving average and k-NN windows are fixed in samples, they cover a
shorter time span as $n$ grows.

## Setting

- SNR levels: 0, 5, 10, 15 dB.
- Noise realisations: seeds 2025–2027 (the figure uses these three for every $n$;
  `results_n250.csv` also contains seeds 2028 and 2029).

## Running

```bash
./run_all.sh          # experiment.py for every (n, seed), then plot.py
python plot.py        # only redraw the figures from results/
```

The ellipsoidal intersection tests scale as $n^2$: a single run takes seconds for
$n = 250$, under a minute for $n = 500$, and several minutes for $n = 750$.

## Outputs

- `results/results_n<n>.csv` — RMSE (overall, x, y) and the selected scales for each
  (seed, SNR, filter).
- `rmse_vs_snr_sampling.pdf` — RMSE versus SNR, one panel per $n$ (thesis Figure 5.8).
- `rmse_vs_n_10dB.pdf` — RMSE versus $n$ at 10 dB, and the ellipsoidal filter across SNR.
