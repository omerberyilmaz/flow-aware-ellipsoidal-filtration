#!/bin/bash
# Experiment 06: chirp denoising with n = 250, 500 and 750 samples.
# 3 noise realisations (seeds 2025-2027), SNR = 0, 5, 10, 15 dB.
# n = 750 is slow (the ellipsoid intersection tests scale as n^2): several minutes per run.
cd "$(dirname "$0")"
for N in 250 500 750; do
  for SEED in 2025 2026 2027; do
    python experiment.py $N $SEED 0 5 10 15
  done
done
python plot.py
