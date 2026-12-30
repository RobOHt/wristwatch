"""Find, in a dataset's numeric columns, the signals that could describe how a camera moves.

Nothing here has to be right about which one it is. `pick` measures every candidate and keeps the one that explains the
video best, which also settles which arm a camera sits on when the column names do not say.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .clock import Episode, Report, measure
from .motion import GyroLog, JointLog, MotionLog, PoseLog

Columns = dict[str, np.ndarray]

CAMERA = re.compile(r"wrist|hand|gripper|arm|end_effector|umi\d|ego|head", re.IGNORECASE)
NOT_A_CAMERA = re.compile(
    r"depth|seg_|tactile|_ir|fisheye|_rec$|third|overlay|track|scene|high|front|top|side", re.IGNORECASE
)
SKIP = re.compile(
    r"action|cmd|target|command|velocity|effort|torque|force|tactile|keypoint|valid|confidence|timestamp|width"
)


@dataclass(frozen=True)
class Signal:
    name: str
    build: Callable[[np.ndarray, Columns], MotionLog]


def _flat(names) -> list[str]:
    if isinstance(names, dict):
        names = next(iter(names.values()), [])
    return [str(n).lower() for n in names or [] if isinstance(n, (str, int))]


def _joints(column: str, at: list[int]) -> Callable[[np.ndarray, Columns], MotionLog]:
    return lambda t, c: JointLog.build(t, c[column][:, at])


def _pose(column: str, xyz: list[int], rot: list[int], how: str) -> Callable[[np.ndarray, Columns], MotionLog]:
    def build(t, c):
        q = np.asarray(c[column], float)
        r = q[:, rot]
        if how == "quat":
            r = Rotation.from_quat(np.where(np.linalg.norm(r, axis=1, keepdims=True) > 1e-6, r, [[0, 0, 0, 1.0]]))
        elif how == "rotvec":
            r = Rotation.from_rotvec(r)
        else:
            r = Rotation.from_euler("xyz", r)
        return PoseLog.build(t, q[:, xyz], r)

    return build


def _matrix(column: str) -> Callable[[np.ndarray, Columns], MotionLog]:
    """A 4 x 4 row-major transform. `world2cam` is turned around, because the camera's own motion is what moves the picture."""

    def build(t, c):
        m = np.asarray(c[column], float).reshape(-1, 4, 4)
        r, p = Rotation.from_matrix(m[:, :3, :3]), m[:, :3, 3]
        if "world2" in column.lower():
            r = r.inv()
            p = -r.apply(p)
        return PoseLog.build(t, p, r)

    return build


def candidates(features: dict[str, dict]) -> list[Signal]:
    """`features` is the block of that name in a LeRobot info.json."""
    found: list[Signal] = []
    for column, spec in features.items():
        if spec.get("dtype") not in ("float32", "float64") or SKIP.search(column.lower()):
            continue
        shape = spec.get("shape") or [0]
        size, names = int(shape[0]) if len(shape) == 1 else 0, _flat(spec.get("names"))
        if size == 3 and "position" in column:
            other = next((c for c in features if c.startswith(column.replace("position", "quat"))), None)
            if other and other.endswith("xyzw"):

                def both(t, c, p=column, q=other):
                    return PoseLog.build(t, c[p], Rotation.from_quat(c[q]))

                found.append(Signal(column, both))
            continue
        if size < 6:
            continue
        names, before = names if len(names) == size else [], len(found)
        rates = [i for i, n in enumerate(names) if re.search(r"(^|_|\.)(gx|gyro\.x|gyro_x)$", n)] or (
            [3] if size == 6 and column.endswith("imu") else []
        )
        for i in rates:
            found.append(Signal(f"{column}[gyro]", lambda t, c, k=column, i=i: GyroLog.build(t, c[k][:, i : i + 3])))
        if rates and "imu" in column:
            continue
        if size == 16 and names[:2] == ["m00", "m01"]:
            found.append(Signal(column, _matrix(column)))
            continue
        quat = [i for i, n in enumerate(names) if re.search(r"(^|_|\.)qx$", n)]
        for i in quat:
            if i >= 3 and i + 3 < size:
                tag = names[i].removesuffix("qx").strip("_.") or column
                found.append(
                    Signal(f"{column}[{tag}]", _pose(column, [i - 3, i - 2, i - 1], [i, i + 1, i + 2, i + 3], "quat"))
                )
        turns = [i for i, n in enumerate(names) if re.search(r"(^|_|\.)(rx|roll)$", n)]
        for i in turns:
            if i >= 3 and i + 2 < size and re.search(r"(^|_|\.)z$", names[i - 1]):
                tag = names[i - 1].removesuffix("z").strip("_.") or column
                for how in ("rotvec", "euler"):
                    at = [i - 3, i - 2, i - 1], [i, i + 1, i + 2]
                    found.append(Signal(f"{column}[{tag}] as {how}", _pose(column, *at, how)))
        if len(found) > before:
            continue
        if size <= 9:
            found.append(Signal(column, _joints(column, list(range(min(size, 8))))))
        elif size in (12, 14, 16, 18, 26, 28):
            starts = {
                0,
                size // 2,
                7 if size == 28 else 0,
            }  # 28: both arms first, then both hands, or arm and hand by side
            for first in sorted(starts):
                last = min(first + min(size // 2, 7 if size == 28 else 8), size)
                found.append(Signal(f"{column}[{first}:{last}]", _joints(column, list(range(first, last)))))
        else:
            sides = {
                s: [i for i, n in enumerate(names) if s in n and "grip" not in n and "hand" not in n][:9]
                for s in ("left", "right")
            }
            for side, at in sides.items():
                if len(at) >= 5:
                    found.append(Signal(f"{column}[{side}]", _joints(column, at)))
    return found


def cameras(features: dict[str, dict]) -> list[str]:
    videos = [k for k, v in features.items() if v.get("dtype") == "video"]
    return [v for v in videos if CAMERA.search(v) and not NOT_A_CAMERA.search(v.split(".")[-1])]


def pick(signals: list[Signal], recordings: list[dict], **options) -> tuple[Signal, Report]:
    """Measure every candidate, return the one that explains the video best.

    Each recording: {name, flow, frame_times, log_times, columns, meta}.
    """
    best: tuple[Signal, Report] | None = None
    problems = []
    for signal in signals:
        try:
            episodes = [
                Episode(
                    r["name"],
                    r["flow"],
                    r["frame_times"],
                    signal.build(r["log_times"], r["columns"]),
                    r.get("meta", {}),
                )
                for r in recordings
            ]
            report = measure(episodes, **options)
        except (ValueError, KeyError, np.linalg.LinAlgError) as problem:
            problems.append(f"{signal.name}: {problem}")
            continue
        if best is None or report.explained > best[1].explained:
            best = signal, report
    if best is None:
        raise ValueError("no motion signal could be measured. " + "; ".join(problems))
    return best
