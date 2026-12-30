"""The same planted shifts given to physlint 0.6.1 (rule temporal.signal_alignment, switched on) and to wristwatch, as real LeRobot v2.1 folders.

Each folder has 12 episodes and the wrist camera. In every copy three episodes get their state and action rows moved by 3 or 6 frames.
"""
import io, json, os, re, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from wristwatch.lerobot import Dataset, sample, _get
from wristwatch.signals import cameras
from wristwatch.align import shift_rows
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "cache", "versus")
SETS = ["youliangtan/so101-table-cleanup", "VoicAndrei/so100_kitchen", "sicsai/sort_cubes_slide_rgby", "limxdynamics/tron2-sort-fruits", "geonmin-kim/RoboDojo-VisualMarker", "arturaah/ur5_place_and_pour_nuts_camera_shifts", "dunnolab/so-combined-ru", "limxdynamics/tron2-desktop-clean"]
N = 12
def build(name):
    base = f"{ROOT}/{name.split('/')[1]}/clean"
    if os.path.exists(base + "/meta/info.json"): return base
    d = Dataset.open(name); cam = [c for c in cameras(d.features) if re.search("wrist|hand|gripper", c, re.I)][0]
    rows = [r for r in sample(d.rows([cam]), N + 6, min_length=120) if r.length == 0 or r.length < 1200][:N]
    keep = {k: v for k, v in d.features.items() if v.get("dtype") != "video" or k == cam}
    os.makedirs(f"{base}/data/chunk-000", exist_ok=True); os.makedirs(f"{base}/videos/chunk-000/{cam}", exist_ok=True); os.makedirs(base + "/meta", exist_ok=True)
    total, eps = 0, []
    for i, r in enumerate(rows):
        t = pd.read_parquet(io.BytesIO(d._read(r.data))); t["episode_index"] = i; t["index"] = np.arange(total, total + len(t)); t["task_index"] = 0; total += len(t)
        t.to_parquet(f"{base}/data/chunk-000/episode_{i:06d}.parquet"); open(f"{base}/videos/chunk-000/{cam}/episode_{i:06d}.mp4", "wb").write(d._read(r.videos[cam][0])); eps.append(dict(episode_index=i, tasks=["t"], length=len(t)))
    info = dict(d.info, features=keep, total_episodes=N, total_frames=total, total_tasks=1, total_videos=N, total_chunks=1, chunks_size=1000, splits=dict(train=f"0:{N}"))
    open(base + "/meta/episodes.jsonl", "w").write("\n".join(map(json.dumps, eps))); open(base + "/meta/tasks.jsonl", "w").write(json.dumps(dict(task_index=0, task="t")))
    json.dump(info, open(base + "/meta/info.json", "w")); return base
def plant(base, k):
    """copy k: episodes k, k + 4, k + 8 are shifted"""
    out = base.replace("/clean", f"/plant{k}"); done = os.path.exists(out + "-ww.json") and os.path.exists(out + "-physlint.json")
    if not done: shutil.rmtree(out, ignore_errors=True); shutil.copytree(base, out)
    fps = json.load(open(base + "/meta/info.json"))["fps"]; truth = {}
    for j, i in enumerate((k, k + 4, k + 8)):
        frames = [3, -6, 6, -3][(k + j) % 4]; truth[i] = -frames
        if done: continue
        p = f"{out}/data/chunk-000/episode_{i:06d}.parquet"; t = pd.read_parquet(p)
        for c in [c for c, v in json.load(open(base + "/meta/info.json"))["features"].items() if v.get("dtype") in ("float32", "float64") and c != "timestamp"]:  # the whole log, not only observation.state
            if c in t: t[c] = list(shift_rows(np.stack([np.atleast_1d(x) for x in t[c].to_numpy()]), frames * 1000 / fps, fps)[0].astype(np.float32))
        t.to_parquet(p)
    return out, truth
def physlint(folder):
    if os.path.exists(folder + "-physlint.json"): return open(folder + "-physlint.json").read().split("\n--\n")[0], ""
    cfg = folder + "/physlint.yaml"; open(cfg, "w").write("rules:\n  temporal.signal_alignment: {}\n"); rep = folder + "-physlint.json"
    r = subprocess.run(["uvx", "--from", "physlint[all]==0.6.1", "physlint", "check", folder, "--config", cfg, "--format", "json"], stdin=subprocess.DEVNULL, capture_output=True, text=True)
    open(rep, "w").write(r.stdout + "\n--\n" + r.stderr); return r.stdout, r.stderr
def ours(folder):
    if os.path.exists(folder + "-ww.json"): return json.load(open(folder + "-ww.json"))
    out = folder + "-ww.json"; subprocess.run([sys.executable, "-m", "wristwatch.cli", "check", folder, "--episodes", str(N), "--jobs", "2", "--seconds", "45", "--json", out], stdin=subprocess.DEVNULL, capture_output=True, text=True); return json.load(open(out))
def found(folder):
    """episodes each tool says are off against the rest, physlint by its own rule, wristwatch by a limit of 1.5 frames set here"""
    out, err = physlint(folder); rep = json.loads(out)
    p = {int(re.search(r"(\d+)$", f["location"]["episode"]).group(1)): f["observed"].get("lag_frames") for r in rep["results"] if r["rule_id"] == "temporal.signal_alignment" for f in r["findings"] if "image" in (f["location"].get("stream") or "")}
    w = ours(folder); cam = next(iter(w["cameras"].values())); sure = [r for r in cam["readings"] if r["sure"]]; fps = w["fps"]
    mid = np.median([r["offset_ms"] for r in sure]) if sure else 0
    q = {int(r["name"]): (r["offset_ms"] - mid) * fps / 1000 for r in sure if abs(r["offset_ms"] - mid) * fps / 1000 > 1.5}
    return p, q, {int(r["name"]): r["offset_ms"] * fps / 1000 for r in sure}
def one(job):
    name, k = job; base = f"{ROOT}/{name.split('/')[1]}/clean"
    folder, truth = (base, {}) if k < 0 else plant(base, k)
    return name, k, truth, *found(folder)
if __name__ == "__main__":
    if sys.argv[1] == "build":
        with ThreadPoolExecutor(8) as pool: print(list(pool.map(build, SETS)))
    else:
        with ThreadPoolExecutor(6) as pool: res = list(pool.map(one, [(n, k) for n in SETS[int(sys.argv[2]):int(sys.argv[3])] for k in (-1, 0, 1, 2, 3)]))
        json.dump([dict(dataset=a, copy=b, truth=c, physlint=d, wristwatch=e, offsets=f) for a, b, c, d, e, f in res], open(f"{ROOT}/part{sys.argv[2]}.json", "w"))
        for a, b, c, d, e, f in res: print(a, b, "planted", c, "| physlint", d, "| wristwatch", {i: round(v, 1) for i, v in e.items()}, f"sure {len(f)}")
