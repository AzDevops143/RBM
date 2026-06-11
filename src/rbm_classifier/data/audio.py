"""Synthetic audio dataset and spectral feature extraction.

Three acoustic classes are generated as 1-second waveforms at 8 kHz:

  0. tone      : a single sinusoid with random fundamental frequency
  1. chord     : a major triad (three harmonically related sinusoids)
  2. noisy_am  : amplitude-modulated noise burst

Features are a log-magnitude spectrogram computed with a Hann-windowed
short-time Fourier transform, averaged over time and reduced to
``n_bands`` mel-like bands, which yields a fixed-length vector per clip.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

CLASS_NAMES = ["tone", "chord", "noisy_am"]
SAMPLE_RATE = 8000
DURATION_S = 1.0


def _stft_log_mag(x: np.ndarray, n_fft: int = 256, hop: int = 128) -> np.ndarray:
    """Log-magnitude STFT, shape (frames, n_fft // 2 + 1)."""
    window = np.hanning(n_fft)
    frames = []
    for start in range(0, len(x) - n_fft + 1, hop):
        seg = x[start : start + n_fft] * window
        spec = np.abs(np.fft.rfft(seg))
        frames.append(np.log1p(spec))
    return np.asarray(frames)


def _band_average(spec_frame: np.ndarray, n_bands: int) -> np.ndarray:
    """Average frequency bins into n_bands contiguous bands."""
    edges = np.linspace(0, spec_frame.shape[-1], n_bands + 1, dtype=int)
    return np.array(
        [spec_frame[..., edges[i] : edges[i + 1]].mean(axis=-1) for i in range(n_bands)]
    ).T


def extract_features(waveform: np.ndarray, n_bands: int = 48) -> np.ndarray:
    """Fixed-length spectral feature vector for one waveform."""
    spec = _stft_log_mag(waveform)          # (frames, bins)
    banded = _band_average(spec, n_bands)   # (frames, n_bands)
    mean = banded.mean(axis=0)
    std = banded.std(axis=0)
    return np.concatenate([mean, std])      # (2 * n_bands,)


def _synth_clip(label: int, rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0.0, DURATION_S, int(SAMPLE_RATE * DURATION_S), endpoint=False)
    if label == 0:  # pure tone
        f0 = rng.uniform(200.0, 800.0)
        x = np.sin(2.0 * np.pi * f0 * t + rng.uniform(0, 2 * np.pi))
    elif label == 1:  # major triad
        f0 = rng.uniform(200.0, 500.0)
        x = (
            np.sin(2 * np.pi * f0 * t)
            + np.sin(2 * np.pi * f0 * 1.25 * t)
            + np.sin(2 * np.pi * f0 * 1.5 * t)
        ) / 3.0
    else:  # amplitude-modulated noise
        fm = rng.uniform(2.0, 8.0)
        env = 0.5 * (1.0 + np.sin(2 * np.pi * fm * t))
        x = env * rng.normal(0.0, 1.0, size=t.shape)
    x = x + rng.normal(0.0, 0.05, size=t.shape)  # sensor noise
    return x / (np.abs(x).max() + 1e-9)


def make_dataset(
    n_per_class: int = 80, seed: int = 0, n_bands: int = 48
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (X, y): feature matrix and integer labels."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for label in range(len(CLASS_NAMES)):
        for _ in range(n_per_class):
            X.append(extract_features(_synth_clip(label, rng), n_bands=n_bands))
            y.append(label)
    return np.asarray(X), np.asarray(y)
