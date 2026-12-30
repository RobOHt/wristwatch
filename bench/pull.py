"""Pull flow grids and logs (no pictures) of one dataset into bench/cache, so that every later step runs offline."""
import os, re, sys, time
import numpy as np
from wristwatch.flow import video_flow
from wristwatch.lerobot import Dataset, sample
from wristwatch.signals import cameras
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get("WW_CACHE", "cache"))
def pull(name, episodes=10, seconds=20.0, cams=None):
    out = f"{CACHE}/{name.replace('/', '__')}.npy"
    if os.path.exists(out): return "cached"
    os.makedirs(CACHE, exist_ok=True)
    d = Dataset.open(name)
    cams = cams or [c for c in cameras(d.features) if re.search("wrist|hand|gripper|umi", c, re.I)][:2]
    rec = []
    for r in sample(d.rows(cams), episodes, files=2):
        col = d.columns(r, int(seconds * d.fps)); n = len(next(iter(col.values())))
        rec.append(dict(name=str(r.index), task=r.task, n=n, columns={k: v.astype(np.float32) for k, v in col.items()}, flow={c: video_flow(d.locate(p), s, n, d.fps) for c, (p, s) in r.videos.items()}))
    if len(rec) < 3: raise ValueError(f"only {len(rec)} episodes")
    np.save(out, np.array(dict(id=name, root=d.root, fps=d.fps, features={k: {a: v.get(a) for a in ("dtype", "shape", "names")} for k, v in d.features.items()}, recordings=rec), dtype=object), allow_pickle=True)
    return f"{len(rec)} episodes, {len(cams)} cameras"
if __name__ == "__main__":
    t = time.time()
    try: print(sys.argv[1], pull(sys.argv[1], cams=sys.argv[2:]), f"{time.time() - t:.0f}s", flush=True)
    except Exception as e: print(sys.argv[1], "FAILED", repr(e)[:160], flush=True)
