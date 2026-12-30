"""Loads the raw survey pulls kept outside this repository (flow grids and state columns, no pictures)."""
import json, os, sys, glob
import numpy as np
from wristwatch.signals import candidates, pick
LAB = os.environ.get("WRISTWATCH_LAB", "lab")
CAT = {r["id"]: r for r in json.load(open(f"{LAB}/catalog.json"))}
def features(rid):
    return {k: dict(dtype="float32", shape=v[0], names=v[1]) for k, v in CAT[rid]["nums"].items()}
def recordings(z, cam):
    out = []
    for e in z["eps"]:
        flow, _, k, _ = e["cam"][cam]
        n = min(k, len(next(iter(e["num"].values()))))
        t = np.arange(n) * 1000.0 / z["fps"]
        out.append(dict(name=str(e["ep"]), flow=flow[: n - 1], frame_times=t, log_times=t, columns={a: b[:n] for a, b in e["num"].items()}, meta=dict(task=e.get("task", ""))))
    return out
def one(path):
    z = np.load(path, allow_pickle=True).item(); rows = []
    for cam in z["eps"][0]["cam"]:
        try:
            s, r = pick(candidates(features(z["id"])), recordings(z, cam)); rows.append((z["id"], z["fps"], cam, s.name, r))
        except ValueError as e: rows.append((z["id"], z["fps"], cam, str(e)[:100], None))
    return rows
if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    paths = sys.argv[1:] or sorted(glob.glob(LAB + "/survey/*.npy"))
    with ProcessPoolExecutor(4) as pool:
        for rows in pool.map(one, paths):
            for rid, fps, cam, name, r in rows:
                print(f"{rid} {cam.split('.')[-1]} <{name}>" + ("" if r is None else f" {r.offset_ms:.0f}ms expl={r.explained} rounds={r.rounds} " + " ".join((f"{x.offset_ms:.0f}[{x.low_ms:.0f},{x.high_ms:.0f}]{x.explained:.2f}" + ("" if x.sure else "?") + (f"!{x.step_at}:{x.step_ms:.0f}" if x.step_at else "")) for x in r.readings)))
