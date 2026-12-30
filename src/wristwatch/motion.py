"""Motion logs. Each one can say how the camera's carrier moved between any two moments, in any unit of time."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def _interp(times: np.ndarray, values: np.ndarray, at: np.ndarray) -> np.ndarray:
    at = np.clip(at, times[0], times[-1])
    i = np.clip(np.searchsorted(times, at, side="right") - 1, 0, len(times) - 2)
    a = ((at - times[i]) / (times[i + 1] - times[i]))[:, None]
    return values[i] * (1 - a) + values[i + 1] * a


def _fresh(*arrays: np.ndarray) -> np.ndarray:
    """True for rows that are not a short-lived copy of the row before, as a slower log on a faster clock leaves behind."""
    from .clock import short_runs

    same = np.all([np.all(np.diff(a, axis=0) == 0, axis=1) for a in arrays], axis=0)
    return np.r_[True, ~short_runs(same)]


def _strict(times: np.ndarray, *arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    """Drop samples whose stamp does not move forward, which would make interpolation undefined."""
    times = np.asarray(times, float)
    keep = np.r_[True, np.diff(np.maximum.accumulate(times)) > 0]
    keep &= np.isfinite(times)
    return (times[keep], *(np.asarray(a, float)[keep] for a in arrays))


@dataclass
class PoseLog:
    """Position and orientation of anything rigidly attached to the camera. The mounting does not need to be known."""

    times: np.ndarray
    position: np.ndarray
    rotation: Rotation

    kind = "pose"

    @classmethod
    def build(cls, times, position, rotation: Rotation) -> PoseLog:
        p, q = np.asarray(position, float), rotation.as_quat()
        new = _fresh(p, q)
        t, p, q = _strict(np.asarray(times)[new], p[new], q[new])
        return cls(t, p, Rotation.from_quat(q))

    def step(self, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, None]:
        a, b = (np.clip(x, self.times[0], self.times[-1]) for x in (a, b))
        slerp = Slerp(self.times, self.rotation)
        ra, rb = slerp(a), slerp(b)
        shift = _interp(self.times, self.position, b) - _interp(self.times, self.position, a)
        return np.concatenate([ra.inv().apply(shift), (ra.inv() * rb).as_rotvec()], 1), None


@dataclass
class JointLog:
    """Joint positions of the arm that carries the camera. No robot model needed: the Jacobian is learned."""

    times: np.ndarray
    joints: np.ndarray

    kind = "joints"

    @classmethod
    def build(cls, times, joints) -> JointLog:
        q = np.asarray(joints, float)
        new = _fresh(q)
        t, q = _strict(np.asarray(times)[new], q[new])
        if np.abs(q).max() < 7:  # radians: undo wraps at pi
            q = np.unwrap(q, axis=0)
        return cls(t, q)

    def step(self, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        qa, qb = _interp(self.times, self.joints, a), _interp(self.times, self.joints, b)
        return qb - qa, (qa + qb) / 2


@dataclass
class GyroLog:
    """Angular rates from an IMU next to the camera, as head-worn recorders store. The unit does not matter."""

    times: np.ndarray
    turned: np.ndarray  # rates added up over time

    kind = "gyro"

    @classmethod
    def build(cls, times, rates) -> GyroLog:
        t, w = _strict(times, rates)
        area = (w[1:] + w[:-1]) / 2 * np.diff(t)[:, None]
        return cls(t, np.concatenate([np.zeros((1, w.shape[1])), np.cumsum(area, 0)]))

    def step(self, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, None]:
        return _interp(self.times, self.turned, b) - _interp(self.times, self.turned, a), None


MotionLog = PoseLog | JointLog | GyroLog
