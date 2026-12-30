"""The estimator.

For a camera bolted to a moving part, the picture's motion is close to a linear function of the logged motion of that
part, whatever the lens, the mounting and the units. So the log is moved in time, a linear model from logged motion to
optical flow is fitted on the OTHER episodes, and the offset at which it predicts this episode's video best is the offset
between the two clocks.

Sign: a positive offset means the log runs late. The picture at time t shows the pose that the log reports at t + offset.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .motion import MotionLog

BLOCK = 15  # frames per bootstrap block, so that neighbouring frames are never treated as independent
RIDGE = 3e-3


@dataclass
class Episode:
    name: str
    flow: np.ndarray  # (n - 1, k) motion seen between frame i and i + 1
    frame_times: np.ndarray  # (n,) ms
    log: MotionLog
    meta: dict = field(default_factory=dict)
    repeats: float = 0.0  # share of the moving frames that were copies of the frame before

    def __post_init__(self) -> None:
        n = min(len(self.flow), len(self.frame_times) - 1)
        self.flow, self.frame_times = self.flow[:n], np.asarray(self.frame_times, float)[: n + 1]
        copy = copies(self.flow)
        moving = np.convolve(np.abs(self.flow).max(1, initial=0), np.ones(9) / 9, "same") > 0.5
        if moving.any():
            self.repeats = round(float(copy[moving].mean()), 3)
        # The flow from a copy to the next picture equals the flow from the original, so copies can simply be dropped.
        # Left in, they lock the answer to zero whenever a converter repeated the row together with its picture.
        self.flow, self.frame_times = self.flow[~copy], self.frame_times[np.r_[True, ~copy]]
        self.frame_index = np.flatnonzero(np.r_[True, ~copy])  # back to frame numbers in the file


STILL = 0.05  # pixels at flow.WIDTH
LONGEST_HOLD = 3  # a longer run of equal pictures is a camera at rest, or frozen, and is kept as evidence


def copies(flow: np.ndarray) -> np.ndarray:
    """True where a picture repeats the one before it, for short runs only."""
    return short_runs(np.abs(flow).max(1, initial=0) < STILL)


def short_runs(same: np.ndarray, longest: int = LONGEST_HOLD) -> np.ndarray:
    edges = np.flatnonzero(np.diff(np.r_[False, same, False]))
    out = same.copy()
    for a, b in zip(edges[::2], edges[1::2], strict=True):
        if b - a > longest:
            out[a:b] = False
    return out


@dataclass
class Reading:
    name: str
    offset_ms: float
    low_ms: float
    high_ms: float
    explained: float  # share of the video's motion that the log predicts at the best offset
    explained_as_stored: float  # the same share with the two clocks as they were delivered
    frames: int
    repeats: float
    sure: bool
    why_unsure: str = ""
    step_at: int | None = None  # frame where the offset changes inside the episode
    step_ms: float = 0.0
    curve: list[float] = field(default_factory=list)
    meta: dict = field(default_factory=dict)


@dataclass
class Report:
    offset_ms: float
    explained: float
    readings: list[Reading]
    grid_ms: list[float]
    curve: list[float]
    rounds: int


class _Fit:
    """Scales shared by all episodes, so that features and flow are comparable across them."""

    def __init__(self, episodes: list[Episode]):
        steps = [e.log.step(e.frame_times[:-1], e.frame_times[1:]) for e in episodes]
        delta = np.concatenate([s[0] for s in steps])
        self.scale = delta.std(0)
        self.keep = self.scale > 1e-7 * max(1.0, float(self.scale.max(initial=0)))
        if not self.keep.any():
            raise ValueError("the motion log never moves")
        self.pose = steps[0][1] is None
        if not self.pose:
            where = np.concatenate([s[1] for s in steps])
            self.mean, self.std = where.mean(0), where.std(0) + 1e-6
        size = np.concatenate([np.linalg.norm(e.flow, axis=1) for e in episodes])
        self.flow_scale = float(np.median(size)) + 1e-3

    def features(self, episode: Episode, offset: float) -> np.ndarray:
        return self.shape(*episode.log.step(episode.frame_times[:-1] + offset, episode.frame_times[1:] + offset))

    def shape(self, delta: np.ndarray, where: np.ndarray | None) -> np.ndarray:
        d = delta[:, self.keep] / self.scale[self.keep]
        if self.pose:
            return d
        z = np.clip((where - self.mean) / self.std, -3, 3)[:, self.keep]
        return np.concatenate([d, *(d * z[:, [j]] for j in range(z.shape[1]))], 1)

    def target(self, episode: Episode) -> tuple[np.ndarray, np.ndarray]:
        y = episode.flow / self.flow_scale
        w = 1 / np.maximum(1, np.linalg.norm(y, axis=1) / 6)[:, None]  # one cut or flash must not decide the answer
        return y * w, w


def peak(grid: np.ndarray, score: np.ndarray) -> float:
    i = int(np.argmax(score))
    if 0 < i < len(grid) - 1:
        a, b, c = score[i - 1 : i + 2]
        if a - 2 * b + c < 0:
            return float(grid[i] + 0.5 * (a - c) / (a - 2 * b + c) * (grid[1] - grid[0]))
    return float(grid[i])


def _solve(gram: np.ndarray, cross: np.ndarray, rows: int) -> np.ndarray:
    return np.linalg.solve(gram + RIDGE * rows * np.eye(len(gram)), cross)


def _step(grid: np.ndarray, blocks: np.ndarray, noise: float) -> tuple[int, float, float, float] | None:
    """Does one offset hold for the whole episode? Compare it with the best two-offset split of the same blocks.

    Returns the block where the second offset starts, both offsets, and the error left over with the two of them.
    """
    n = len(blocks)
    if n < 8:
        return None
    left = np.cumsum(blocks, 0)
    whole = left[-1]
    best = min(range(4, n - 3), key=lambda k: left[k - 1].min() + (whole - left[k - 1]).min())
    a, b = left[best - 1], whole - left[best - 1]
    gain = whole.min() - a.min() - b.min()
    first, second = peak(grid, -a), peak(grid, -b)
    frame = float(np.abs(grid[1] - grid[0]))
    inside = 0 < np.argmin(a) < len(grid) - 1 and 0 < np.argmin(b) < len(grid) - 1
    if inside and gain > noise and abs(second - first) > frame:
        return best, first, second, float(a.min() + b.min())
    return None


def measure(
    episodes: list[Episode],
    reach_ms: float = 400.0,
    step_ms: float | None = None,
    rounds: int = 3,
    max_width_ms: float | None = None,
    min_explained: float = 0.1,
    seed: int = 0,
) -> Report:
    """Offsets for a set of episodes recorded with the same rig. Needs at least three."""
    episodes = [e for e in episodes if len(e.flow) >= 40]
    if len(episodes) < 3:
        raise ValueError("needs at least three episodes of 40 frames or more")
    period = float(np.median(np.concatenate([np.diff(e.frame_times) for e in episodes])))
    step_ms = step_ms or min(period, 40.0)
    reach_ms = min(reach_ms, 0.2 * min(e.frame_times[-1] - e.frame_times[0] for e in episodes))
    k = max(3, int(np.ceil(reach_ms / step_ms)))
    grid = np.arange(-k, k + 1) * step_ms
    fit = _Fit(episodes)
    targets = [fit.target(e) for e in episodes]
    # rows whose shifted log would fall outside the recording are left out at every offset, so all offsets see the same rows
    rows = [
        (e.frame_times[:-1] + grid[0] >= e.log.times[0]) & (e.frame_times[1:] + grid[-1] <= e.log.times[-1])
        for e in episodes
    ]
    rows = [r if r.sum() >= 30 else np.ones_like(r) for r in rows]
    y = [t[0][r] for t, r in zip(targets, rows, strict=True)]
    w = [t[1][r] for t, r in zip(targets, rows, strict=True)]
    total = np.array([(v**2).sum() for v in y]) + 1e-9

    def feats(i: int, offset: float) -> np.ndarray:
        return fit.features(episodes[i], offset)[rows[i]] * w[i]

    def models(offsets: np.ndarray, use: np.ndarray) -> list[np.ndarray]:
        """For each episode, the motion model learned on every other episode in `use`."""
        xs = [feats(i, o) for i, o in enumerate(offsets)]
        grams, crosses = [x.T @ x for x in xs], [x.T @ v for x, v in zip(xs, y, strict=True)]
        out = []
        for i in range(len(xs)):
            others = [j for j in np.flatnonzero(use) if j != i]
            out.append(
                _solve(sum(grams[j] for j in others), sum(crosses[j] for j in others), sum(len(y[j]) for j in others))
            )
        return out

    # first pass: one offset for everybody
    # (the mean of shares that cannot fall below zero, so one frozen or foreign video cannot decide for the rest)
    everyone = np.ones(len(episodes), bool)
    shares = np.zeros((len(episodes), len(grid)))
    for j, offset in enumerate(grid):
        for i, model in enumerate(models(np.full(len(episodes), offset), everyone)):
            shares[i, j] = 1 - ((y[i] - feats(i, offset) @ model) ** 2).sum() / total[i]
    pooled = np.maximum(shares, 0).mean(0)
    shared = peak(grid, pooled)
    use = shares.max(1) > min_explained
    if use.sum() < 3:
        use = everyone
    offsets = np.full(len(episodes), shared)

    # then every episode its own clock, with a model learned on the others at their own clocks
    design = [[feats(i, o) for o in grid] for i in range(len(episodes))]
    done = 0
    curves: list[np.ndarray] = []
    for done in range(1, rounds + 1):
        curves = []
        fresh = offsets.copy()
        for i, model in enumerate(models(offsets, use)):
            err = np.stack([((y[i] - x @ model) ** 2).sum(1) for x in design[i]], 1)
            curves.append(err)
            share = 1 - err.sum(0) / total[i]
            # an episode the model cannot explain must not drag the others along
            fresh[i] = peak(grid, share) if share.max() > min_explained else shared
        good = np.array([1 - c.sum(0).min() / t for c, t in zip(curves, total, strict=True)]) > min_explained
        moved = np.abs(fresh - offsets).max()
        offsets, use = fresh, good if good.sum() >= 3 else use
        if moved < 1.0:
            break

    rng = np.random.default_rng(seed)
    limit = max_width_ms or max(2 * period, 50.0)
    readings = []
    zero = int(np.argmin(np.abs(grid)))
    for e, err, tot, row in zip(episodes, curves, total, rows, strict=True):
        parts = np.array_split(np.arange(len(err)), max(1, round(len(err) / BLOCK)))
        starts, blocks = [p[0] for p in parts], np.stack([err[p].sum(0) for p in parts])
        share = 1 - err.sum(0) / tot
        picks = rng.integers(0, len(blocks), (200, len(blocks)))
        spread = np.array([peak(grid, -blocks[p].sum(0)) for p in picks])
        low, high = np.percentile(spread, [5, 95])
        offset, best = peak(grid, share), float(share.max())
        step = _step(grid, blocks, 0.03 * tot)
        if step is not None and 1 - step[3] / tot >= min_explained:
            # two clocks: quote the one that holds for longer, with its own interval
            cut, first, second, left = step
            part = slice(0, cut) if cut >= len(blocks) - cut else slice(cut, None)
            offset, best = (first if part.start == 0 else second), float(1 - left / tot)
            size = len(blocks[part])
            spread = np.array([peak(grid, -blocks[part][p].sum(0)) for p in rng.integers(0, size, (200, size))])
            low, high = np.percentile(spread, [5, 95])
        else:
            step = None
        why = ""
        if best < min_explained:
            why = "the log does not explain this video"
        elif abs(offset) >= grid[-1] - step_ms / 2:
            why = "the best offset is at the edge of the search"
        elif high - low > limit:
            why = "too little motion to pin the offset down"
        readings.append(
            Reading(
                name=e.name,
                offset_ms=round(offset, 1),
                low_ms=round(float(low), 1),
                high_ms=round(float(high), 1),
                explained=round(best, 3),
                explained_as_stored=round(float(share[zero]), 3),
                frames=len(e.flow) + 1,
                repeats=e.repeats,
                sure=not why,
                why_unsure=why,
                step_at=int(e.frame_index[np.flatnonzero(row)[starts[step[0]]]]) if step and not why else None,
                step_ms=round(step[2] - step[1], 1) if step and not why else 0.0,
                curve=[round(float(s), 4) for s in share],
                meta=e.meta,
            )
        )
    return Report(
        offset_ms=round(shared, 1),
        explained=round(float(pooled.max()), 3),
        readings=readings,
        grid_ms=[float(g) for g in grid],
        curve=[round(float(v), 4) for v in pooled],
        rounds=done,
    )


def trace(episodes: list[Episode], report: Report, name: str, fine: int = 4, reach_ms: float = 400.0) -> dict:
    """The evidence for one reading as two curves, for a person to line up: motion seen in the picture, motion in the log.

    Both are projected on the direction in which the log's prediction varies most. The log's curve reaches past both ends
    of the video, so that it can be slid by up to `reach_ms`.
    """
    readings = {r.name: r for r in report.readings}
    episodes = [e for e in episodes if len(e.flow) >= 40]
    fit = _Fit(episodes)
    gram, cross, rows = 0, 0, 0
    for e in episodes:
        r = readings[e.name]
        if e.name == name or not r.sure:
            continue
        y, w = fit.target(e)
        x = fit.features(e, r.offset_ms) * w
        gram, cross, rows = gram + x.T @ x, cross + x.T @ y, rows + len(x)
    if not rows:
        raise ValueError("no other episode was measured, so there is nothing to compare with")
    model = _solve(gram, cross, rows)
    e = next(e for e in episodes if e.name == name)
    period = float(np.median(np.diff(e.frame_times)))
    at = np.arange(e.frame_times[0] - reach_ms, e.frame_times[-1] + reach_ms, period / fine)
    delta, where = e.log.step(at, at + period)
    predicted = fit.shape(delta, where) @ model
    seen = e.flow / fit.flow_scale * period / np.diff(e.frame_times)[:, None]
    axis = np.linalg.svd(predicted - predicted.mean(0), full_matrices=False)[2][0]
    axis = axis * (1 if axis[np.argmax(np.abs(axis))] > 0 else -1)
    return dict(
        video_ms=(e.frame_times[:-1] + e.frame_times[1:]) / 2,
        video=seen @ axis,
        log_ms=at + period / 2,
        log=predicted @ axis,
        reading=readings[name],
    )
