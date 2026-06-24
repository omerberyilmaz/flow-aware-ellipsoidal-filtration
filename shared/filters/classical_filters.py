# Fixed and adaptive moving-average filters used as baselines in the denoising experiments.

from __future__ import annotations

import numpy as np
from scipy.fft import rfft


def estimate_dominant_frequency(segment: np.ndarray) -> float:
    """Estimate dominant frequency of a signal segment via FFT (cycles/sample)."""
    N = len(segment)
    if N < 4:
        return 1.0 / N
    spectrum = np.abs(rfft(segment * np.hanning(N)))
    dominant_index = np.argmax(spectrum[1:]) + 1
    return dominant_index / N


def standard_boxcar_filter(signal: np.ndarray, window_size: int = 20) -> np.ndarray:
    """Fixed-window moving average."""
    return np.convolve(signal, np.ones(window_size) / window_size, mode="same")


def adaptive_boxcar_filter(
    signal: np.ndarray,
    freq_est_window: int = 50,
) -> np.ndarray:
    """Moving average whose window size adapts to local signal frequency (Nyquist half-period rule)."""
    signal = np.asarray(signal, dtype=float)
    N = len(signal)
    filtered = np.zeros(N)
    half_est = freq_est_window // 2

    for i in range(N):
        segment = signal[max(0, i - half_est) : min(N, i + half_est)]
        f_dom = estimate_dominant_frequency(segment)
        win_size = max(1, int(1.0 / (2.0 * f_dom))) if f_dom > 0 else N
        half_win = win_size // 2
        filtered[i] = np.mean(signal[max(0, i - half_win) : min(N, i + half_win + 1)])

    return filtered
