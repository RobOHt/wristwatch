"""Apply a measured offset: move the log in time so that every row describes its own picture."""

from __future__ import annotations

import numpy as np


def shift_rows(values: np.ndarray, offset_ms: float, fps: float, wrap: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Rows of `values` re-read `offset_ms` later on a fixed-rate clock, plus a mask of rows that really had data.

    Use linear=positions only. For angles that wrap at pi pass wrap=True. Rows whose new time falls outside the episode
    repeat the first or last row and are False in the mask, so a loader can drop them instead of training on them.
    """
    values = np.asarray(values, float)
    if values.ndim != 2 or len(values) < 2:
        raise ValueError("expected a (rows, dims) array with at least two rows")
    source = np.unwrap(values, axis=0) if wrap else values
    at = np.arange(len(values)) + offset_ms * fps / 1000
    inside = (at >= 0) & (at <= len(values) - 1)
    at = np.clip(at, 0, len(values) - 1)
    i = np.minimum(at.astype(int), len(values) - 2)
    a = (at - i)[:, None]
    out = source[i] * (1 - a) + source[i + 1] * a
    if wrap:
        out = (out + np.pi) % (2 * np.pi) - np.pi
    return out, inside
