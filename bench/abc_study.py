"""ABC-130k, the LeRobot copy (rows on a 30 Hz grid) and 20 of its original recordings (own stamps on every message)."""
import glob, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from wristwatch import Episode, JointLog, measure
from wristwatch.cli import groups
LAB = os.environ.get("WRISTWATCH_LAB", "lab"); HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache", "abc"); os.makedirs(CACHE, exist_ok=True)
def raw(path):
    out = f"{CACHE}/{os.path.basename(path)[:-5]}.npz"
    if not os.path.exists(out):
        import av
        from mcap.reader import make_reader
        from mcap_protobuf.decoder import DecoderFactory
        from wristwatch.flow import grid_flow
        T, V, z = {}, {}, {}
        for _, c, m, d in make_reader(open(path, "rb"), decoder_factories=[DecoderFactory()]).iter_decoded_messages(topics=[f"/{s}-{k}" for s in ("left", "right") for k in ("wrist-camera", "arm-state")]):
            T.setdefault(c.topic, []).append(m.log_time / 1e6); V.setdefault(c.topic, []).append(d.data if "camera" in c.topic else list(d.position))
        t0 = min(t[0] for t in T.values())
        for s in ("left", "right"):
            codec = av.CodecContext.create("h264", "r")
            def frames(chunks=V[f"/{s}-wrist-camera"][:900]):
                for c in chunks: yield from (f.to_ndarray(format="gray") for f in codec.decode(av.Packet(c)))
                yield from (f.to_ndarray(format="gray") for f in codec.decode(None))
            z[s + "_flow"] = grid_flow(frames()); z[s + "_tc"] = np.array(T[f"/{s}-wrist-camera"]) - t0; z[s + "_ts"] = np.array(T[f"/{s}-arm-state"]) - t0; z[s + "_q"] = np.array(V[f"/{s}-arm-state"])
        np.savez_compressed(out, **z)
    z = np.load(out); return dict(name=os.path.basename(path)[:-5], **{k: z[k] for k in z})
def study(eps, label):
    rep = measure(eps); s = [r for r in rep.readings if r.sure]
    print(label, f"{len(s)}/{len(rep.readings)} sure", " | ".join(f"{np.median(g):+.0f} ms x{len(g)} ({min(g):+.0f}..{max(g):+.0f})" for g in groups([r.offset_ms for r in s], 25)))
    return rep
def main():
    out = {}
    files = [p for p in sorted(glob.glob(LAB + "/mcap/*.mcap")) if not p.endswith("/a.mcap")]
    with ProcessPoolExecutor(6) as pool: R = list(pool.map(raw, files))
    for s in ("left", "right"):
        rep = study([Episode(r["name"], r[s + "_flow"], r[s + "_tc"], JointLog.build(r[s + "_ts"], r[s + "_q"])) for r in R], f"original, own stamps, {s}")
        out["raw_" + s] = [dict(name=r.name, offset=r.offset_ms, low=r.low_ms, high=r.high_ms, sure=r.sure, explained=r.explained, stored=r.explained_as_stored) for r in rep.readings]
        # same messages, paired by position instead of by stamp
        study([Episode(r["name"], r[s + "_flow"], np.arange(len(r[s + "_flow"]) + 1) * 33.333, JointLog.build(np.arange(len(r[s + "_q"])) * 33.333, r[s + "_q"])) for r in R if len(r[s + "_q"]) == len(r[s + "_tc"])], f"original, paired by row, {s}")
    E = [e for p in sorted(glob.glob(LAB + "/abc/*.npy")) for e in np.load(p, allow_pickle=True).item()["eps"]]
    both = {}
    for k, s in enumerate(("left", "right")):
        eps = []
        for e in E:
            f = e["cam"][f"observation.images.{s}_wrist"][0]; t = np.arange(len(f) + 1) * 1000 / 30; q = e["num"]["observation.state"][: len(t), 7 * k : 7 * k + 7]
            eps.append(Episode(str(e["ep"]), f, t, JointLog.build(t, q), dict(task=e["task"], wide=e.get("wide"))))
        rep = study(eps, f"LeRobot copy, {s}")
        for r in rep.readings: both.setdefault(r.name, dict(task=r.meta["task"]))[s] = dict(offset=r.offset_ms, low=r.low_ms, high=r.high_ms, sure=r.sure, explained=r.explained, stored=r.explained_as_stored, why=r.why_unsure)
    out["copy"] = both
    p = np.array([(v["left"]["offset"], v["right"]["offset"]) for v in both.values() if v["left"]["sure"] and v["right"]["sure"]]); d = np.abs(p[:, 0] - p[:, 1])
    print(f"{len(p)} episodes sure in both: r = {np.corrcoef(p.T)[0, 1]:.2f}, difference median {np.median(d):.0f} ms, 90% {np.percentile(d, 90):.0f} ms")
    m = p.mean(1); print("late by 40 ms or more:", (m > 40).sum(), " under 40:", (m <= 40).sum(), np.round(np.sort(m[m <= 40])))
    json.dump(out, open(f"{HERE}/results_abc.json", "w"), indent=1)
if __name__ == "__main__": main()
