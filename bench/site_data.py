"""Collects every number on the page from the result files. The page holds no typed-in measurements."""
import collections, glob, json, os, re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); J = lambda n: json.load(open(f"{HERE}/{n}.json"))
COPY = {"DROID": r"droid", "ABC-130k": r"abc_?-?130k|abc-molmoact2"}
def matter():
    R = collections.defaultdict(lambda: collections.defaultdict(list))
    for p in sorted(glob.glob(HERE + "/results_matter_[0-2]_[0-3]*.json")):
        for k, v in json.load(open(p))["results"].items():
            for g, x in v.items(): R[k][g] += x
    return {k: {g: dict(median=round(float(np.median(x)), 3), n=len(x)) for g, x in v.items()} for k, v in R.items()}
ODD = ("fold_a_paper_plane", "put_the_screwdriver")  # re-timed by the mirror, and a 848 x 480 station: left out of the 640 x 480 count
def planted():
    rows = json.load(open(HERE + "/results_planted.json")); s = [r for r in rows if "got" in r]; ok = [r for r in s if r["sure"] and r["base_sure"]]; e = np.array([abs(r["got"] - r["shift"]) for r in ok])
    g = [r for r in rows if "lost" in r and r["base_sure"]]; hit = lambda r: r["found_at"] is not None and abs(r["found_at"] - r["cut"]) <= 45 and r["found_ms"] > 0
    return dict(readings=len(rows), datasets=len({r["dataset"] for r in ok}), tried=len({r["dataset"] for r in rows}), sure=round(float(np.mean([r["base_sure"] for r in rows])), 3), n=len(ok), median=round(float(np.median(e)), 1), p90=round(float(np.percentile(e, 90)), 1), new95=round(float(np.percentile([abs(r["got"] - r["shift"]) for r in ok if not any(re.search(v, r["dataset"], re.I) for v in COPY.values())], 95)), 1), p95=round(float(np.percentile(e, 95)), 1), over_frame=round(float(np.mean(e > 33)), 4), points=[[round(r["shift"], 1), round(r["got"], 1)] for r in ok],
        gaps=[dict(lost=f"{lo} to {hi}", found=round(float(np.mean([hit(r) for r in g if lo <= r["lost"] <= hi])), 3), n=sum(lo <= r["lost"] <= hi for r in g)) for lo, hi in ((2, 3), (4, 5), (6, 8))], false_steps=round(float(np.mean([r["base_step"] is not None for r in rows if r["base_sure"]])), 4), untouched=sum(r["base_sure"] for r in rows))
def versus():
    R = json.load(open(HERE + "/results_versus.json")); out = dict(planted=0, physlint=0, wristwatch=0, false_physlint=0, false_wristwatch=0, untouched=0, datasets=len({r["dataset"] for r in R}))
    for r in R:
        t = {int(k): v for k, v in r["truth"].items()}; p, w = ({int(k): v for k, v in r[x].items()} for x in ("physlint", "wristwatch"))
        out["false_physlint"] += sum(i not in t for i in p); out["false_wristwatch"] += sum(i not in t for i in w); out["untouched"] += 12 - len(t)
        out["planted"] += len(t); out["physlint"] += sum(i in p for i in t); out["wristwatch"] += sum(i in w and abs(w[i] - v) < 2 for i, v in t.items())
    return out
def abc():
    R = J("results_abc"); st = J("results_stations"); rows = []
    for ep, v in R["copy"].items():
        l, r = v["left"], v["right"]
        if l["sure"] or r["sure"]: rows.append(dict(ep=int(ep), task=v["task"], shape=st[ep], left=l["offset"] if l["sure"] else None, right=r["offset"] if r["sure"] else None))
    both = np.array([(x["left"], x["right"]) for x in rows if x["left"] is not None and x["right"] is not None]); mean = lambda x: np.mean([v for v in (x["left"], x["right"]) if v is not None]); g = collections.defaultdict(list)
    for x in rows: g[x["shape"]].append(mean(x))
    raw = [x["offset"] for s in ("raw_left", "raw_right") for x in R[s] if x["sure"] and not x["name"].startswith(ODD)]
    ci = [(abs(v["left"]["offset"] - v["right"]["offset"]), np.hypot(*(v[k]["high"] - v[k]["low"] for k in ("left", "right"))) / 2) for v in R["copy"].values() if v["left"]["sure"] and v["right"]["sure"]]
    return dict(rows=rows, covered=round(float(np.mean([a <= b for a, b in ci])), 3), sampled=len(R["copy"]), agree=round(float(np.corrcoef(both.T)[0, 1]), 2), diff=round(float(np.median(np.abs(both[:, 0] - both[:, 1]))), 1), both=len(both), groups={k: dict(n=len(v), median=round(float(np.median(v)), 1), low=round(float(min(v)), 1), high=round(float(max(v)), 1)) for k, v in g.items()}, raw=dict(n=len(raw), files=sum(not x["name"].startswith(ODD) for x in R["raw_left"]), median=round(float(np.median(raw)), 1), low=min(raw), high=max(raw)))
def survey():
    out, seen = [], set()
    for r in J("results_survey"):
        if r["id"] in seen: continue
        seen.add(r["id"])
        cams = [c for c in r["cameras"] if "error" not in c]
        src = next((k for k, v in COPY.items() if re.search(v, r["id"], re.I)), "")
        out.append(dict(id=r["id"], part=r["part"], fps=r["fps"], copy=src, simulated="mujoco" in r["id"], cameras=[dict(camera=re.split(r"[./]", c["camera"].removesuffix("/rgb/image"))[-1], measured=c["measured"], of=c["of"], median=c["median"], low=c["low"], high=c["high"], stored=c["stored"], explained=c["explained"], groups=c["groups"], repeats=c["repeats"]) for c in cams]))
    return out
def shares(rows):
    """Datasets that are neither copies of another one here nor simulated, with at least five sure readings from one camera."""
    x = [(r, max((c for c in r["cameras"]), key=lambda c: c["measured"])) for r in rows if r["cameras"] and not r["simulated"] and not r["copy"]]; x = [(r, c) for r, c in x if c["measured"] >= 5]
    return dict(datasets=len(rows), own=len(x), frame=sum(abs(c["median"]) >= 1000 / r["fps"] for r, c in x), video_late=sum(c["median"] <= -1000 / r["fps"] for r, c in x), within10=sum(abs(c["median"]) <= 10 for r, c in x))
def main():
    d = J("results_droid"); q = np.array([(x["low"] <= d["median"] <= x["high"]) for x in d["readings"] if x["sure"]])
    data = dict(droid=dict(d, readings=[dict(lab=x["lab"], offset=x["offset"], low=x["low"], high=x["high"]) for x in d["readings"]], covered=round(float(q.mean()), 3), from_stamps=round(float(np.percentile([abs(x["offset"]) for x in d["readings"] if x["sure"]], 90)), 1)), planted=planted(), versus=versus(), abc=abc(), matter=matter(), gripper={k: v for k, v in J('results_gripper').items() if k != 'readings'}, survey=(sv := survey()), shares=shares(sv), flows=[json.load(open(p)) for p in sorted(glob.glob(HERE + "/results_flow_[1-5].json"))])
    json.dump(data, open(HERE + "/../docs/data.json", "w"), separators=(",", ":"), allow_nan=False)
    for k in ("planted", "versus", "matter"): print(k, {a: b for a, b in data[k].items() if a != "points"})
    print("abc", {k: v for k, v in data["abc"].items() if k != "rows"}); print("droid", {k: v for k, v in data["droid"].items() if k != "readings"}); print(data["shares"], data["gripper"]); print(len(data["survey"]), "datasets", os.path.getsize(HERE + "/../docs/data.json"))
main()
