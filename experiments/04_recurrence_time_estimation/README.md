# Experiment 4 — Recurrence Time Estimation on a Chirp Signal

## Overview

This experiment estimates the **recurrence times** (first return times) of a chirp signal using topological and geometric methods. Recurrence time analysis reveals the quasi-periodicity and dynamical structure of the signal.

## Method

1. Generate a chirp signal and embed it via delay embedding (Takens' theorem)
2. Define a **Poincaré section** in the reconstructed phase space
3. Detect crossings of the section to record return times
4. Analyze the distribution of recurrence times

## Parameters

| Parameter | Description | Default |
|---|---|---|
| `f0` | Starting frequency (Hz) | `1.0` |
| `f1` | Ending frequency (Hz) | `10.0` |
| `duration` | Signal duration (seconds) | `10.0` |
| `sample_rate` | Samples per second | `512` |
| `embedding_dim` | Delay embedding dimension | `3` |
| `delay` | Embedding lag | `5` |
| `section_threshold` | Distance threshold for section crossing | `0.05` |

## Results

Saved in [`results/`](results/):
- Delay-embedded phase portrait
- Poincaré section crossings plot
- Recurrence time histogram

## How to Run

```bash
jupyter notebook experiment.ipynb
```

## References

- Takens, *Detecting Strange Attractors in Turbulence*, 1981
- Eckmann et al., *Recurrence Plots of Dynamical Systems*, 1987
