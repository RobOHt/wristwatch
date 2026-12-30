"""Planted shifts and planted gaps, on real recordings. `python bench/planted.py dev|heldout`"""
import glob, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from wristwatch import Episode, measure
from wristwatch.signals import candidates, pick
HERE = os.path.dirname(os.path.abspath(__file__))
def recordings(z, cam):
    out = []
    for r in z["recordings"]:
        n = min(r["n"], len(r["flow"][cam]) + 1); t = np.arange(n) * 1000 / z["fps"]
        out.append(dict(name=r["name"], flow=r["flow"][cam][: n - 1], frame_times=t, log_times=t, columns={k: v[:n] for k, v in r["columns"].items()}, meta=dict(task=r["task"])))
    return out
def one(path):
    z = np.load(path, allow_pickle=True).item(); fps = z["fps"]; rng = np.random.default_rng(11); rows = []
    for cam in z["recordings"][0]["flow"]:
        rec = recordings(z, cam)
        try: sig, base = pick(candidates(z["features"]), rec)
        except ValueError: continue
        logs = [sig.build(r["log_times"], r["columns"]) for r in rec]; mk = lambda i, flow=None, times=None: Episode(rec[i]["name"], rec[i]["flow"] if flow is None else flow, rec[i]["frame_times"] if times is None else times, logs[i])
        names = [r.name for r in base.readings]
        for i in range(len(rec)):
            if rec[i]["name"] not in names: continue
            b = base.readings[names.index(rec[i]["name"])]; row = dict(dataset=z["id"], camera=cam, episode=b.name, base=b.offset_ms, base_sure=b.sure, base_step=b.step_at, base_step_ms=b.step_ms, explained=b.explained, stored=b.explained_as_stored, frames=b.frames)
            shift = float(rng.uniform(-200, 200)); others = [mk(j) for j in range(len(rec)) if j != i]; t = rec[i]["frame_times"]
            r = [x for x in measure([*others, mk(i, times=t + shift)]).readings if x.name == b.name]     # pictures stamped `shift` later: the offset drops by it
            if r: row |= dict(shift=shift, got=b.offset_ms - r[-1].offset_ms, sure=r[-1].sure)
            n = len(t); k = int(rng.integers(2, 9)); cut = int(rng.integers(n // 3, 2 * n // 3))
            if n > 200:  # frames lost: the pictures after the cut are filed k rows too early
                f = np.delete(rec[i]["flow"], np.s_[cut : cut + k], 0); f[cut - 1] = rec[i]["flow"][cut - 1 : cut + k].sum(0)
                r = [x for x in measure([*others, mk(i, flow=f, times=t[: len(f) + 1])]).readings if x.name == b.name]
                if r: row |= dict(lost=k, cut=cut, found_at=r[-1].step_at, found_ms=r[-1].step_ms, gap_sure=r[-1].sure, frame=1000 / fps)
            rows.append(row)
    return rows
def summary(rows, label):
    s = [r for r in rows if "got" in r]; both = [r for r in s if r["sure"] and r["base_sure"]]
    e = np.array([abs(r["got"] - r["shift"]) for r in both]); a = np.array([abs(r["got"] - r["shift"]) for r in s])
    print(f"{label}: {len(rows)} readings from {len({r['dataset'] for r in rows})} datasets, {np.mean([r['base_sure'] for r in rows]):.0%} sure")
    print(f"  shifts, sure n={len(e)}: median error {np.median(e):.1f} ms, 90% {np.percentile(e, 90):.1f}, 95% {np.percentile(e, 95):.1f}, over 33 ms {np.mean(e > 33):.1%}; everything n={len(a)}: median {np.median(a):.1f}, 90% {np.percentile(a, 90):.1f}")
    g = [r for r in rows if "lost" in r and r["base_sure"]]; hit = lambda r: r["found_at"] is not None and abs(r["found_at"] - r["cut"]) <= 45 and r["found_ms"] > 0
    for lo, hi in ((2, 3), (4, 5), (6, 8)):
        x = [r for r in g if lo <= r["lost"] <= hi]
        if x: print(f"  {lo} to {hi} frames lost: found {np.mean([hit(r) for r in x]):.0%} of {len(x)}")
    c = [r for r in rows if r["base_sure"]]; print(f"  untouched episodes with a claimed step: {np.mean([r['base_step'] is not None for r in c]):.1%} of {len(c)}")
if __name__ == "__main__":
    files = sorted(glob.glob(HERE + "/cache/*.npy"))
    with ProcessPoolExecutor(int(os.environ.get("JOBS", 8))) as pool: rows = [r for x in pool.map(one, files) for r in x]
    json.dump(rows, open(f"{HERE}/results_planted.json", "w")); summary(rows, "held-out")
