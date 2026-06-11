"""Synthetic video dataset and spatiotemporal feature extraction.

Each sample is a short grayscale clip of shape (frames, H, W). Classes
differ in motion pattern, which forces the features to capture temporal
structure rather than single-frame appearance:

  0. horizontal : a vertical bar sweeping left to right
  1. vertical   : a horizontal bar sweeping top to bottom
  2. radial     : a circle expanding from the centre

Features concatenate (a) the temporal-mean frame downsampled to a coarse
grid and (b) the mean absolute frame difference image on the same grid,
plus simple global motion statistics.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

CLASS_NAMES = ["horizontal", "vertical", "radial"]
FRAMES, HEIGHT, WIDTH = 16, 32, 32


def _downsample(img: np.ndarray, grid: int = 8) -> np.ndarray:
    """Block-average a (H, W) image to (grid, grid)."""
    h, w = img.shape
    return img.reshape(grid, h // grid, grid, w // grid).mean(axis=(1, 3))


def extract_features(clip: np.ndarray, grid: int = 8) -> np.ndarray:
    """Fixed-length feature vector for one clip of shape (T, H, W)."""
    mean_frame = _downsample(clip.mean(axis=0), grid)
    diffs = np.abs(np.diff(clip, axis=0))
    motion_map = _downsample(diffs.mean(axis=0), grid)
    motion_energy = diffs.mean(axis=(1, 2))  # per-transition global motion
    return np.concatenate(
        [mean_frame.ravel(), motion_map.ravel(), motion_energy]
    )  # 8*8 + 8*8 + (T-1) dims


def _synth_clip(label: int, rng: np.random.Generator) -> np.ndarray:
    clip = np.zeros((FRAMES, HEIGHT, WIDTH))
    thickness = rng.integers(3, 6)
    if label == 0:  # horizontal sweep
        for t in range(FRAMES):
            x = int((t / FRAMES) * (WIDTH - thickness))
            clip[t, :, x : x + thickness] = 1.0
    elif label == 1:  # vertical sweep
        for t in range(FRAMES):
            y = int((t / FRAMES) * (HEIGHT - thickness))
            clip[t, y : y + thickness, :] = 1.0
    else:  # expanding circle
        yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
        cy = HEIGHT / 2 + rng.uniform(-3, 3)
        cx = WIDTH / 2 + rng.uniform(-3, 3)
        dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        for t in range(FRAMES):
            r = 2.0 + (t / FRAMES) * (HEIGHT / 2 - 2.0)
            clip[t] = ((dist > r - 2.0) & (dist < r + 2.0)).astype(float)
    clip += rng.normal(0.0, 0.08, size=clip.shape)
    return np.clip(clip, 0.0, 1.0)


def make_dataset(n_per_class: int = 80, seed: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """Return (X, y): feature matrix and integer labels."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for label in range(len(CLASS_NAMES)):
        for _ in range(n_per_class):
            X.append(extract_features(_synth_clip(label, rng)))
            y.append(label)
    return np.asarray(X), np.asarray(y)
