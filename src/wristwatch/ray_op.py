"""The same check as a Ray Data pipeline: one row per episode and camera in, one reading out.

    readings = check_dataset("lerobot/svla_so100_pickplace", episodes=50).to_pandas()

Decoding and optical flow run in parallel tasks, one CPU each, and only the flow grid travels on (about 6 kB per second of
video). The estimator then runs once per camera, because every episode is measured with a model learned on the others.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import asdict

import numpy as np

from .flow import video_flow
from .lerobot import Dataset, sample
from .signals import cameras, candidates, pick


def flow_row(row: dict) -> dict:
    """Map operator. A video that cannot be read becomes a row with an error, it does not stop the job."""
    try:
        path = Dataset(row["dataset"], row["root"]).locate(row["path"])
        flow = video_flow(path, row["start"], row["count"], row["fps"])
        return row | dict(flow=flow.tobytes(), pairs=len(flow), error="")
    except Exception as problem:  # noqa: BLE001  (av, network and Hub errors have no common base)
        return row | dict(flow=b"", pairs=0, error=f"{type(problem).__name__}: {problem}"[:300])


def measure_camera(group):
    """Group operator, pandas in and out."""
    import pandas as pd

    first = group.iloc[0]
    data = Dataset(first["dataset"], first["root"])
    data.info = json.loads(first["info"])
    recordings, out = [], []
    for r in group.sort_values("episode").to_dict("records"):
        if r["error"]:
            out.append(dict(camera=r["camera"], name=str(r["episode"]), sure=False, why_unsure=r["error"]))
            continue
        flow = np.frombuffer(r["flow"], np.float32).reshape(r["pairs"], -1)
        times = np.arange(r["count"]) * 1000 / r["fps"]
        columns = {k: np.asarray(v).reshape(len(times), -1) for k, v in pickle.loads(r["columns"]).items()}
        recordings.append(dict(name=str(r["episode"]), flow=flow, frame_times=times, log_times=times, columns=columns))
    try:
        signal, report = pick(candidates(data.features), recordings)
        for reading in report.readings:
            row = asdict(reading)
            row.pop("curve"), row.pop("meta")
            out.append(dict(camera=first["camera"], signal=signal.name, **row))
    except ValueError as problem:
        out += [dict(camera=first["camera"], name=r["name"], sure=False, why_unsure=str(problem)) for r in recordings]
    return pd.DataFrame(out)


def jobs(name: str, episodes: int, seconds: float, revision: str | None = None, seed: int = 0) -> list[dict]:
    data = Dataset.open(name, revision)
    cams, rows = cameras(data.features), []
    for r in sample(data.rows(cams), episodes, seed):
        columns = data.columns(r, int(seconds * data.fps))
        count = len(next(iter(columns.values())))
        for camera, (path, start) in r.videos.items():
            rows.append(
                dict(
                    dataset=data.name, root=data.root, info=json.dumps(data.info), fps=data.fps, episode=r.index, camera=camera,
                    path=path, start=start, count=count, columns=pickle.dumps(columns),
                )
            )  # fmt: skip
    return rows


def check_dataset(name: str, episodes: int = 50, seconds: float = 25, revision: str | None = None, seed: int = 0):
    import ray

    rows = jobs(name, episodes, seconds, revision, seed)
    flows = ray.data.from_items(rows, override_num_blocks=len(rows)).map(flow_row, num_cpus=1)
    return flows.groupby("camera").map_groups(measure_camera, batch_format="pandas")
