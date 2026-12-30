"""Offsets of every measured dataset as published."""
import glob, json, os, sys, re
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from wristwatch.cli import groups
from wristwatch.signals import candidates, pick
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from planted import recordings
import devset
HERE = os.path.dirname(os.path.abspath(__file__)); CAT = devset.CAT
def one(path):
    if "/survey/" in path:
        z = np.load(path, allow_pickle=True).item(); feats, part = devset.features(z["id"]), "development"; cams = {c: devset.recordings(z, c) for c in z["eps"][0]["cam"]}
    else:
        z = np.load(path, allow_pickle=True).item(); feats, part = z["features"], "ego and UMI" if "cache_ego" in path else "held-out"; cams = {c: recordings(z, c) for c in z["recordings"][0]["flow"]}
    r = CAT[z["id"]]; out = dict(id=z["id"], part=part, fps=z["fps"], robot=r["robot"], license=(r["lic"] or [""])[0], downloads=r["dl"], episodes_total=r["eps"], cameras=[])
    for cam, rec in cams.items():
        try: s, rep = pick(candidates(feats), rec)
        except ValueError as e: out["cameras"].append(dict(camera=cam, error=str(e)[:200])); continue
        g = [x for x in rep.readings if x.sure]; o = [x.offset_ms for x in g]
        out["cameras"].append(dict(camera=cam, signal=s.name, measured=len(g), of=len(rep.readings), median=round(float(np.median(o)), 1) if o else None, low=min(o, default=None), high=max(o, default=None), explained=round(float(np.median([x.explained for x in g])), 3) if g else None, stored=round(float(np.median([x.explained_as_stored for x in g])), 3) if g else None, repeats=round(float(np.median([x.repeats for x in rep.readings])), 3), groups=[[round(float(np.median(q)), 1), len(q)] for q in groups(o, 1000 / z["fps"])], readings=[[x.name, x.offset_ms, x.low_ms, x.high_ms, x.explained, x.sure, x.step_at, x.step_ms] for x in rep.readings]))
    return out
if __name__ == "__main__":
    files = sorted(glob.glob(devset.LAB + "/survey/*.npy") + glob.glob(HERE + "/cache/*.npy") + glob.glob(HERE + "/cache_ego/*.npy"))
    with ProcessPoolExecutor(8) as pool: rows = list(pool.map(one, files))
    json.dump(rows, open(HERE + "/results_survey.json", "w"), indent=0)
    for r in sorted(rows, key=lambda r: r["part"]):
        for c in r["cameras"]: print(f"{r['part'][:8]:8s} {r['id'][:52]:52s} {c['camera'].split('.')[-1][:18]:18s}", c.get("error", "")[:60] if "error" in c else f"{c['measured']:2d}/{c['of']:2d} {c['median'] if c['median'] is not None else '':>7} [{c['low']}, {c['high']}] expl {c['stored']}->{c['explained']} rep {c['repeats']} {c['groups'] if len(c['groups'])>1 else ''}")
