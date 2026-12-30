"""Video to motion: a coarse grid of median optical flow between neighbouring frames."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import av
import cv2
import numpy as np

GRID = (4, 6)
WIDTH = 256

cv2.setNumThreads(1)  # parallelism belongs to the caller, one video per worker


def shrink(gray: np.ndarray, width: int = WIDTH) -> np.ndarray:
    h = max(32, round(gray.shape[0] * width / gray.shape[1]))
    return cv2.resize(gray, (width, h), interpolation=cv2.INTER_AREA)


def grid_flow(frames: Iterable[np.ndarray], grid: tuple[int, int] = GRID) -> np.ndarray:
    """(n - 1, 2 * rows * cols) median flow in pixels at WIDTH, one row per pair of neighbouring frames."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    previous, rows = None, []
    for frame in frames:
        small = shrink(frame)
        if previous is not None:
            field = dis.calc(previous, small, None)
            cells = [c for r in np.array_split(field, grid[0], 0) for c in np.array_split(r, grid[1], 1)]
            rows.append(np.concatenate([np.median(c.reshape(-1, 2), 0) for c in cells]))
        previous = small
    return np.asarray(rows, np.float32).reshape(len(rows), 2 * grid[0] * grid[1])


def read_gray(url: str, start: float = 0.0, count: int | None = None, fps: float | None = None) -> Iterator[np.ndarray]:
    """Decode gray frames from a file or URL, beginning at `start` seconds. Reads only what it needs over HTTP."""
    options = {"reconnect": "1", "reconnect_streamed": "1", "timeout": "60000000"} if url.startswith("http") else {}
    with av.open(url, options=options) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        rate = fps or float(stream.average_rate or 30)
        if start > 0.5 / rate:
            container.seek(int((start - 0.01) / stream.time_base), stream=stream)
        seen = 0
        for frame in container.decode(stream):
            if count is not None and seen >= count:
                return
            if float(frame.pts * stream.time_base) < start - 0.4 / rate:
                continue
            seen += 1
            yield frame.to_ndarray(format="gray")


def video_flow(url: str, start: float = 0.0, count: int | None = None, fps: float | None = None) -> np.ndarray:
    return grid_flow(read_gray(url, start, count, fps))
