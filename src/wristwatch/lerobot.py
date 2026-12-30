"""Read a few episodes of a LeRobot dataset (v2.x or v3.0) from the Hub or from disk, without downloading the rest."""

from __future__ import annotations

import io
import json
import re
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import requests

HUB = "https://huggingface.co/datasets"
_session = requests.Session()
_session.headers["User-Agent"] = "wristwatch/0.1"


def _get(url: str, method: str = "get", tries: int = 4, **kwargs) -> requests.Response:
    """The Hub allows 3,000 file requests in five minutes. Wait out the window it reports instead of hammering it."""
    for attempt in range(tries):
        try:
            answer = _session.request(method, url, timeout=120, **kwargs)
        except (requests.ConnectionError, requests.Timeout):
            if attempt == tries - 1:
                raise
            time.sleep(1 + attempt)
            continue
        if answer.status_code == 429 and attempt < tries - 1:
            left = re.search(r"t=(\d+)", answer.headers.get("ratelimit", ""))
            time.sleep(min(310, int(left.group(1)) if left else 30) + 1)
            continue
        answer.raise_for_status()
        return answer
    raise RuntimeError("unreachable")


@dataclass
class Row:
    """Where one episode lives."""

    index: int
    length: int
    data: str
    videos: dict[str, tuple[str, float]]  # camera -> file, first second
    task: str = ""


@dataclass
class Dataset:
    name: str
    root: str  # local folder or Hub URL at a pinned revision
    info: dict = field(default_factory=dict)

    @classmethod
    def open(cls, name: str, revision: str | None = None) -> Dataset:
        if Path(name).expanduser().exists():
            self = cls(Path(name).name, str(Path(name).expanduser()))
        else:
            if revision is None:
                revision = _get(f"https://huggingface.co/api/datasets/{name}").json()["sha"]
            self = cls(name, f"{HUB}/{name}/resolve/{revision}")
        self.info = json.loads(self._read("meta/info.json"))
        return self

    @property
    def fps(self) -> float:
        return float(self.info["fps"])

    @property
    def features(self) -> dict[str, dict]:
        return self.info["features"]

    @property
    def v3(self) -> bool:
        return str(self.info.get("codebase_version", "")).startswith("v3")

    def _read(self, path: str) -> bytes:
        return (
            _get(f"{self.root}/{path}").content if self.root.startswith("http") else Path(self.root, path).read_bytes()
        )

    def _table(self, path: str, columns: list[str] | None = None) -> pd.DataFrame:
        return pd.read_parquet(io.BytesIO(self._read(path)), columns=columns)

    def locate(self, path: str) -> str:
        """A path PyAV can open. On the Hub, the signed address behind the redirect, so that seeking works."""
        if not self.root.startswith("http"):
            return str(Path(self.root, path))
        url = f"{self.root}/{path}"
        hop = _get(url, "head", allow_redirects=False).headers.get("location", url)
        return hop if hop.startswith("http") else f"https://huggingface.co{hop}"

    def rows(self, cameras: list[str]) -> list[Row]:
        i = self.info
        if not self.v3:
            size = int(i.get("chunks_size") or 1000)
            tasks = {}
            try:
                for line in self._read("meta/episodes.jsonl").decode().splitlines():
                    e = json.loads(line)
                    tasks[e["episode_index"]] = (e.get("length", 0), " / ".join(e.get("tasks", [])[:1]))
            except (requests.HTTPError, FileNotFoundError):
                pass
            out = []
            for n in range(int(i["total_episodes"])):
                at = dict(episode_chunk=n // size, episode_index=n)
                video = {c: (i["video_path"].format(video_key=c, **at), 0.0) for c in cameras}
                out.append(
                    Row(n, tasks.get(n, (0, ""))[0], i["data_path"].format(**at), video, tasks.get(n, (0, ""))[1])
                )
            return out
        return [r for part in self._episode_tables() for r in self._v3_rows(part, cameras)]

    def _episode_tables(self):
        for n in range(10_000):
            try:
                yield self._table(f"meta/episodes/chunk-000/file-{n:03d}.parquet")
            except (requests.HTTPError, FileNotFoundError):
                return
            if n == 0 and self.root.startswith("http") and int(self.info["total_episodes"]) > 20_000:
                return  # the first table of a very large dataset already holds tens of thousands of episodes

    def _v3_rows(self, table: pd.DataFrame, cameras: list[str]) -> list[Row]:
        out = []
        for m in table.to_dict("records"):
            videos = {}
            for c in cameras:
                at = dict(chunk_index=int(m[f"videos/{c}/chunk_index"]), file_index=int(m[f"videos/{c}/file_index"]))
                videos[c] = (self.info["video_path"].format(video_key=c, **at), float(m[f"videos/{c}/from_timestamp"]))
            data = self.info["data_path"].format(
                chunk_index=int(m["data/chunk_index"]), file_index=int(m["data/file_index"])
            )
            tasks = m.get("tasks")
            task = str(tasks[0]) if tasks is not None and len(tasks) else ""
            out.append(Row(int(m["episode_index"]), int(m["length"]), data, videos, task))
        return out

    @lru_cache(maxsize=2)  # noqa: B019  (v3 keeps many episodes in one file, and a run only visits a few files)
    def _numbers(self, path: str) -> pd.DataFrame:
        wanted = [k for k, v in self.features.items() if v.get("dtype") in ("float32", "float64") and k != "timestamp"]
        return self._table(path, [*wanted, "episode_index"])

    def columns(self, row: Row, limit: int) -> dict[str, np.ndarray]:
        table = self._numbers(row.data)
        table = table[table["episode_index"] == row.index].iloc[:limit]
        out = {}
        for name in table.columns:
            if name == "episode_index" or table[name].isna().any():
                continue
            values = np.stack([np.atleast_1d(v) for v in table[name].to_numpy()]).astype(float)
            out[name] = values.reshape(len(values), -1)
        return out

    def __hash__(self) -> int:
        return hash(self.root)


def sample(rows: list[Row], count: int, seed: int = 0, files: int = 3, min_length: int = 60) -> list[Row]:
    """A random sample that touches only a few data files, because a v3 data file can be hundreds of megabytes."""
    rng = np.random.default_rng(seed)
    rows = [r for r in rows if r.length == 0 or r.length >= min_length]
    paths = sorted({r.data for r in rows})
    if len(paths) < len(rows):
        keep = {paths[i] for i in rng.permutation(len(paths))[:files]}
        rows = [r for r in rows if r.data in keep]
    return [rows[i] for i in sorted(rng.permutation(len(rows))[:count])]
