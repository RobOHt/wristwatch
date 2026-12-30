import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from wristwatch import Episode, JointLog, PoseLog, measure, shift_rows
from wristwatch.cli import groups
from wristwatch.clock import copies

FPS = 30.0


def smooth(rng, rows, dims, scale=1.0):
    x = rng.normal(size=(rows + 40, dims))
    kernel = np.hanning(21) / np.hanning(21).sum()
    return scale * np.stack([np.convolve(x[:, d], kernel, "same") for d in range(dims)], 1)[20:-20]


def rig(rng, offset_ms, rows=500, mount=None, noise=0.15):
    """A camera with an unknown mount and lens. The log at time t + offset holds the pose of the picture at t."""
    fine = np.arange(rows * 4) * 1000 / FPS / 4
    turn, move = np.cumsum(smooth(rng, len(fine), 3, 0.06), 0), np.cumsum(smooth(rng, len(fine), 3, 0.03), 0)
    truth = PoseLog.build(fine, move, Rotation.from_rotvec(turn))
    frames = np.arange(40, rows - 40) * 1000 / FPS
    step, _ = truth.step(frames[:-1], frames[1:])
    flow = step @ mount + noise * rng.normal(size=(len(step), mount.shape[1])) * (step @ mount).std()
    stamps = np.arange(rows) * 1000 / FPS
    at = np.clip(stamps - offset_ms, 0, fine[-1])
    log = PoseLog.build(
        stamps,
        truth.position[(at / fine[1]).round().astype(int).clip(0, len(fine) - 1)],
        truth.rotation[(at / fine[1]).round().astype(int).clip(0, len(fine) - 1)],
    )
    return flow.astype(np.float32), frames, log


@pytest.fixture
def mount():
    return np.random.default_rng(5).normal(size=(6, 48)) * 60


def test_recovers_one_shared_offset(mount):
    rng = np.random.default_rng(0)
    report = measure([Episode(str(i), *rig(rng, 70, mount=mount)) for i in range(5)])
    assert all(r.sure for r in report.readings)
    assert max(abs(r.offset_ms - 70) for r in report.readings) < 8
    assert report.offset_ms > 0, "a late log must read as positive"


def test_every_episode_has_its_own_clock(mount):
    rng = np.random.default_rng(1)
    truth = [70, 70, 70, -20, 70, -20]
    report = measure([Episode(str(i), *rig(rng, o, mount=mount)) for i, o in enumerate(truth)])
    assert max(abs(r.offset_ms - t) for r, t in zip(report.readings, truth, strict=True)) < 10
    assert [len(g) for g in groups([r.offset_ms for r in report.readings], 33)] == [2, 4]


def test_says_so_when_the_log_belongs_to_another_video(mount):
    rng = np.random.default_rng(2)
    episodes = [Episode(str(i), *rig(rng, 0, mount=mount)) for i in range(5)]
    _, _, foreign = rig(rng, 0, mount=mount)
    episodes[2] = Episode("2", episodes[2].flow, episodes[2].frame_times, foreign)
    report = measure(episodes)
    assert not report.readings[2].sure
    assert [r.sure for i, r in enumerate(report.readings) if i != 2] == [True] * 4


def test_finds_frames_missing_from_the_middle(mount):
    rng = np.random.default_rng(3)
    episodes = [Episode(str(i), *rig(rng, 0, mount=mount)) for i in range(5)]
    flow, frames, log = rig(rng, 0, mount=mount)
    cut = 200
    kept = np.r_[flow[:cut], flow[cut + 6 :]]
    episodes.append(Episode("cut", kept, frames[: len(kept) + 1], log))
    report = measure(episodes)
    last = report.readings[-1]
    assert last.step_at is not None and abs(last.step_at - cut) <= 30
    assert abs(last.step_ms - 200) < 35
    assert all(r.step_at is None for r in report.readings[:-1])


def test_joint_log_needs_no_robot_model(mount):
    rng = np.random.default_rng(4)
    episodes = []
    for i in range(6):
        q = np.cumsum(smooth(rng, 600, 6, 0.08), 0) * 0.3
        t = np.arange(600) * 1000 / FPS
        jac = mount[None] * (1 + 0.3 * np.tanh(q[:, :1, None]))
        d = np.diff(q, axis=0)
        flow = np.einsum("nj,njk->nk", d, jac[:-1])
        k = 2  # the log is two rows late
        episodes.append(
            Episode(str(i), flow[: 600 - k - 1], t[: 600 - k], JointLog.build(t, np.r_[np.repeat(q[:1], k, 0), q[:-k]]))
        )
    report = measure(episodes)
    assert max(abs(r.offset_ms - 2000 / FPS) for r in report.readings) < 5


def test_rows_copied_together_with_their_picture_do_not_lock_the_answer_to_zero(mount):
    """15 Hz recordings padded to 30 by repeating picture and row. Before copies were dropped this read exactly 0."""
    rng = np.random.default_rng(6)
    episodes = []
    for i in range(6):
        flow, frames, log = rig(rng, 66.7, rows=600, mount=mount)
        half = len(flow) // 2
        merged = flow[: 2 * half].reshape(half, 2, -1).sum(1)
        padded = np.zeros((2 * half, flow.shape[1]), np.float32)
        padded[1::2] = merged
        row = np.repeat(np.arange(0, 2 * half + 2, 2), 2)[: 2 * half + 1]
        at = np.searchsorted(log.times, frames[row] - 1)
        episodes.append(
            Episode(
                str(i),
                padded,
                frames[: 2 * half + 1],
                PoseLog.build(frames[: 2 * half + 1], log.position[at], log.rotation[at]),
            )
        )
    report = measure(episodes)
    assert all(abs(r.offset_ms - 66.7) < 15 for r in report.readings)


def test_a_camera_at_rest_is_not_a_run_of_copies():
    flow = np.ones((50, 4))
    flow[10:12] = 0
    flow[20:40] = 0
    assert np.flatnonzero(copies(flow)).tolist() == [10, 11]


def test_needs_three_episodes(mount):
    with pytest.raises(ValueError, match="three"):
        measure([Episode("a", *rig(np.random.default_rng(0), 0, mount=mount))] * 2)


def test_shift_rows_moves_the_log_onto_its_picture():
    x = np.arange(10.0)[:, None]
    moved, real = shift_rows(x, 200, 10)
    assert moved[:, 0].tolist() == [2, 3, 4, 5, 6, 7, 8, 9, 9, 9]
    assert real.tolist() == [True] * 8 + [False] * 2
    angle = (np.linspace(3, 3.4, 9)[:, None] + np.pi) % (2 * np.pi) - np.pi
    wrapped, _ = shift_rows(angle, 50, 10, wrap=True)
    assert np.abs(wrapped).min() > 2.8, "halfway between +179 and -179 degrees is 180, not 0"


def test_world2cam_matrices_give_the_same_motion_as_the_pose():
    from wristwatch.signals import candidates

    rng = np.random.default_rng(8)
    r, p = Rotation.from_rotvec(np.cumsum(smooth(rng, 80, 3, 0.05), 0)), np.cumsum(smooth(rng, 80, 3, 0.02), 0)
    m = np.tile(np.eye(4), (80, 1, 1))
    m[:, :3, :3], m[:, :3, 3] = r.inv().as_matrix(), -r.inv().apply(p)
    names = [f"m{i}{j}" for i in range(4) for j in range(4)]
    (signal,) = candidates({"head_world2cam": dict(dtype="float32", shape=[16], names=names)})
    t = np.arange(80.0)
    a, _ = signal.build(t, {"head_world2cam": m.reshape(80, 16)}).step(t[:-1], t[1:])
    b, _ = PoseLog.build(t, p, r).step(t[:-1], t[1:])
    assert np.allclose(a, b, atol=1e-6)


def test_trace_lines_up_only_after_the_offset_is_applied(mount):
    from wristwatch.clock import trace

    rng = np.random.default_rng(9)
    episodes = [Episode(str(i), *rig(rng, 70, mount=mount)) for i in range(5)]
    t = trace(episodes, measure(episodes), "2")

    def match(offset):
        return np.corrcoef(t["video"], np.interp(t["video_ms"] + offset, t["log_ms"], t["log"]))[0, 1]

    assert match(70) > 0.9
    assert match(70) > match(0) + 0.05


def test_a_gyro_is_enough(mount):
    from wristwatch import GyroLog

    rng = np.random.default_rng(10)
    episodes = []
    for i in range(5):
        t = np.arange(500) * 1000 / FPS
        rate = smooth(rng, 500, 3, 1.0)
        turn = GyroLog.build(t, rate)
        frames = t[20:-20]
        seen, _ = turn.step(frames[:-1] - 45, frames[1:] - 45)
        episodes.append(Episode(str(i), (seen @ mount[3:]).astype(np.float32), frames, GyroLog.build(t, rate * 57.3)))
    report = measure(episodes)
    assert max(abs(r.offset_ms + 45) for r in report.readings) < 5
