"""wristwatch check lerobot/svla_so100_pickplace"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import numpy as np
import requests

from .clock import Report
from .flow import video_flow
from .lerobot import Dataset, sample
from .signals import Signal, cameras, candidates, pick


def _flow(job: tuple[str, str, str, float, int, float]) -> np.ndarray:
    name, revision_root, path, start, count, fps = job
    return video_flow(Dataset(name, revision_root).locate(path), start, count, fps)


def groups(offsets: list[float], gap: float) -> list[list[float]]:
    """Clocks that agree, split wherever two neighbours are further apart than `gap`."""
    out: list[list[float]] = []
    for v in sorted(offsets):
        if out and v - out[-1][-1] <= gap:
            out[-1].append(v)
        else:
            out.append([v])
    return out


def run(name: str, revision: str | None, episodes: int, seconds: float, only: list[str], jobs: int, seed: int) -> dict:
    data = Dataset.open(name, revision)
    videos = [k for k, v in data.features.items() if v.get("dtype") == "video"]
    if unknown := [c for c in only if c not in videos]:
        raise ValueError(f"no video column named {', '.join(unknown)}. Available: {', '.join(videos)}")
    cams = only or cameras(data.features)
    if not cams:
        videos = [k for k, v in data.features.items() if v.get("dtype") == "video"]
        raise ValueError(
            f"no camera looks like it rides on a moving part. Choose one with --camera. Available: {', '.join(videos)}"
        )
    signals = candidates(data.features)
    if not signals:
        raise ValueError("no joint or pose columns found.")
    rows = sample(data.rows(cams), episodes, seed)
    limit = int(seconds * data.fps)
    logs = [data.columns(r, limit) for r in rows]
    counts = [len(next(iter(c.values()))) for c in logs]
    tasks = [(data.name, data.root, *r.videos[c], n, data.fps) for r, n in zip(rows, counts, strict=True) for c in cams]
    with ProcessPoolExecutor(jobs) as pool:
        flows = list(pool.map(_flow, tasks))
    out = dict(dataset=data.name, root=data.root, fps=data.fps, cameras={})
    for k, cam in enumerate(cams):
        recordings = []
        for j, (r, columns, n) in enumerate(zip(rows, logs, counts, strict=True)):
            times = np.arange(n) * 1000 / data.fps
            meta = dict(task=r.task)
            recordings.append(
                dict(
                    name=str(r.index),
                    flow=flows[j * len(cams) + k],
                    frame_times=times,
                    log_times=times,
                    columns=columns,
                    meta=meta,
                )
            )
        try:
            signal, report = pick(signals, recordings)
        except ValueError as problem:
            out["cameras"][cam] = dict(error=str(problem))
            print(f"\n{cam}\n  can't tell: {problem}")
            continue
        out["cameras"][cam] = dict(signal=signal.name, **asdict(report))
        print(describe(cam, signal, report, data.fps))
    return out


def describe(cam: str, signal: Signal, report: Report, fps: float) -> str:
    frame = 1000 / fps
    sure = [r for r in report.readings if r.sure]
    lines = [f"\n{cam}  (driven by {signal.name})"]
    if not sure:
        return "\n".join([*lines, "  can't tell: the log does not explain this video well enough in any episode"])
    mid = float(np.median([r.offset_ms for r in sure]))
    side = "video lags behind the log" if mid < 0 else "log lags behind the video"
    lines.append(
        f"  {side} by {abs(mid):.0f} ms ({abs(mid) / frame:.1f} frames), {len(sure)} of {len(report.readings)} episodes measured"
    )
    split = groups([r.offset_ms for r in sure], frame)
    if len(split) > 1:
        lines.append("  more than one clock: " + ", ".join(f"{np.median(g):+.0f} ms in {len(g)}" for g in split))
    for r in report.readings:
        note = f"can't tell, {r.why_unsure}" if not r.sure else ""
        if r.step_at is not None:
            note = f"offset changes by {r.step_ms:+.0f} ms near frame {r.step_at}"
        lines.append(
            f"    episode {r.name:>6}  {r.offset_ms:+7.1f} ms  [{r.low_ms:+.0f}, {r.high_ms:+.0f}]  explains {max(r.explained, 0):.0%}  {note}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    top = argparse.ArgumentParser(prog="wristwatch", description=__doc__)
    check = top.add_subparsers(dest="command", required=True).add_parser(
        "check", help="measure a LeRobot dataset on the Hub or on disk"
    )
    check.add_argument("dataset")
    check.add_argument("--revision")
    check.add_argument("--episodes", type=int, default=10)
    check.add_argument("--seconds", type=float, default=25, help="how much of each episode to read")
    check.add_argument("--camera", action="append", default=[], help="full column name, repeatable")
    check.add_argument("--jobs", type=int, default=4)
    check.add_argument("--seed", type=int, default=0)
    check.add_argument("--json", metavar="FILE")
    check.add_argument(
        "--limit-ms",
        type=float,
        help="exit with 1 if a measured episode is further off than this, with 2 if a camera could not be measured",
    )
    a = top.parse_args(argv)
    if a.episodes < 3:
        top.error("--episodes must be at least 3, because each episode is measured with a model learned on the others")
    try:
        out = run(a.dataset, a.revision, a.episodes, a.seconds, a.camera, a.jobs, a.seed)
    except (requests.HTTPError, requests.ConnectionError, FileNotFoundError, KeyError, ValueError) as problem:
        code = getattr(getattr(problem, "response", None), "status_code", None)
        if code in (401, 403, 404):
            problem = (
                f"{a.dataset} is not a public LeRobot dataset on the Hub, and there is no local folder of that name"
            )
        print(f"wristwatch: {problem}", file=sys.stderr)
        return 2
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
    if a.limit_ms is not None:
        blind = [c for c, v in out["cameras"].items() if not any(r["sure"] for r in v.get("readings", []))]
        if blind:
            print(f"\nnothing could be measured for {', '.join(blind)}, so the limit was not checked", file=sys.stderr)
            return 2
        late = [
            r for c in out["cameras"].values() for r in c["readings"] if r["sure"] and abs(r["offset_ms"]) > a.limit_ms
        ]
        if late:
            print(f"\n{len(late)} readings are more than {a.limit_ms:.0f} ms off")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
