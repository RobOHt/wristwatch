"""Reference: DROID raw, where every picture carries the time stamp of the camera driver.

Offset 0 here means "the picture shows the arm where the log puts it at the stamp in `frame_received`".
DROID also stores `estimated_capture`, which is that stamp minus a constant 41 ms (droid/camera_utils/camera_readers/zed_camera.py).
"""
import glob, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial.transform import Rotation
from wristwatch import Episode, PoseLog, measure, video_flow
LAB = os.environ.get("WRISTWATCH_LAB", "lab")
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "droid"); os.makedirs(CACHE, exist_ok=True)
def load(d):
    out = f"{CACHE}/{os.path.basename(d.rstrip('/'))}.npz"
    if not os.path.exists(out):
        import h5py
        m = json.load(open(d + "meta.json")); w = str(m["wrist_cam_serial"]); o = h5py.File(d + "trajectory.h5")["observation"]
        cams = o["timestamp/cameras"]
        if f"{w}_frame_received" not in cams or not os.path.exists(d + "wrist.mp4"): return None
        N = 900
        flow = video_flow(d + "wrist.mp4", count=N)
        np.savez_compressed(out, flow=flow, received=cams[f"{w}_frame_received"][:N].astype(float), estimated=cams[f"{w}_estimated_capture"][:N].astype(float), state=o["timestamp/robot_state/read_start"][:N].astype(float), pose=o["robot_state/cartesian_position"][:N])
    z = np.load(out); return {k: z[k] for k in z} | dict(name=os.path.basename(d.rstrip("/")))
def main():
    with ProcessPoolExecutor(8) as pool: rec = [r for r in pool.map(load, sorted(glob.glob(LAB + "/droid/*/"))) if r is not None and len(r["flow"]) > 60]
    eps = []
    for r in rec:
        t0 = r["received"][0]; n = min(len(r["flow"]) + 1, len(r["received"]))
        eps.append(Episode(r["name"], r["flow"], r["received"][:n] - t0, PoseLog.build(r["state"] - t0, r["pose"][:, :3], Rotation.from_euler("xyz", r["pose"][:, 3:])), dict(lab=r["name"].split("+")[0], row_gap=float(np.median(r["received"] - r["state"])))))
    # one model per lab is the real use; one for all labs checks that nothing depends on it
    labs = {}
    for e in eps: labs.setdefault(e.meta["lab"], []).append(e)
    rows = []
    for lab, group in sorted(labs.items()):
        if len(group) < 3: continue
        rep = measure(group); s = [x for x in rep.readings if x.sure]; rows += rep.readings
        print(f"{lab:9s} {len(s)}/{len(group)} sure  offset {np.median([x.offset_ms for x in s]):+.1f} ms  spread {np.std([x.offset_ms for x in s]):.1f}  explains {np.median([x.explained for x in s]):.2f}  " + " ".join(f"{x.offset_ms:+.0f}" + ("" if x.sure else "?") for x in rep.readings))
    s = np.array([x.offset_ms for x in rows if x.sure]); a = np.abs(s - np.median(s))
    print(f"all: {len(s)} sure of {len(rows)}, median {np.median(s):+.1f} ms, std {s.std():.1f}, 90% within {np.percentile(a, 90):.1f} ms, worst {a.max():.1f}; 5..95 width covers the median in {np.mean([(x.low_ms <= np.median(s) <= x.high_ms) for x in rows if x.sure]):.0%}")
    allin = measure(eps); s2 = np.array([x.offset_ms for x in allin.readings if x.sure]); print(f"one model for all labs: {len(s2)} sure, median {np.median(s2):+.1f}, std {s2.std():.1f}")
    json.dump(dict(readings=[dict(name=x.name, offset=x.offset_ms, low=x.low_ms, high=x.high_ms, explained=x.explained, stored=x.explained_as_stored, sure=x.sure, why=x.why_unsure, frames=x.frames, **x.meta) for x in rows], median=float(np.median(s)), std=float(s.std()), p90=float(np.percentile(a, 90))), open(os.path.join(os.path.dirname(CACHE), "..", "results_droid.json"), "w"), indent=1)
if __name__ == "__main__": main()
