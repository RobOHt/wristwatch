"""Short clips plus the two curves behind their readings, for the page."""
import glob, json, os, subprocess, sys
import av, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abc_study, devset
from planted import recordings
from wristwatch import Episode, JointLog, measure
from wristwatch.clock import trace
from wristwatch.flow import WIDTH
from wristwatch.lerobot import Dataset
from wristwatch.signals import candidates, pick
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "docs", "clips"); SECONDS = 9.0
def window(t, fps):
    """The stretch that keeps moving throughout and matches well, so that there is always something to line up."""
    v, m = t["video"], np.interp(t["video_ms"] + t["reading"].offset_ms, t["log_ms"], t["log"]); n, k, best = int(SECONDS * fps), int(1.5 * fps), (-9, 0)
    for a in range(0, max(1, len(v) - n), 5):
        x, y = v[a : a + n], m[a : a + n]; quiet = min(x[i : i + k].std() for i in range(0, n - k, k // 3)) / np.percentile(np.abs(x), 98); c = np.corrcoef(x, y)[0, 1] + 1.5 * min(quiet, 0.4)
        if c > best[0]: best = (c, a)
    return best[1], best[1] + n, best[0]
def encode(frames, fps, path, height=480):
    p = None
    for f in frames:
        h, w = f.shape[:2]
        if p is None: p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "-", "-vf", f"scale=-2:{height}", "-c:v", "libx264", "-crf", "25", "-preset", "slow", "-g", "15", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], stdin=subprocess.PIPE)
        p.stdin.write(f.tobytes())
    p.stdin.close(); p.wait()
def save(key, t, fps, frames, rep, info):
    a, b, _ = window(t, fps); t0 = t["video_ms"][a] - 500 / fps; encode((f for i, f in enumerate(frames) if a <= i < b), fps, f"{OUT}/{key}.mp4"); r = t["reading"]; keep = (t["log_ms"] > t0 - 420) & (t["log_ms"] < t0 + SECONDS * 1000 + 420)
    s = 1 / np.percentile(np.abs(t["video"][a:b]), 99)
    json.dump(dict(key=key, fps=fps, video_ms=[round(float(x - t0), 1) for x in t["video_ms"][a:b]], video=[round(float(x * s), 3) for x in t["video"][a:b]], log_ms=[round(float(x - t0), 1) for x in t["log_ms"][keep]], log=[round(float(x * s), 3) for x in t["log"][keep]], grid=rep.grid_ms, curve=r.curve, offset=r.offset_ms, low=r.low_ms, high=r.high_ms, explained=r.explained, stored=r.explained_as_stored, episode=r.name, **info), open(f"{OUT}/{key}.json", "w")); print(key, r.name, r.offset_ms, r.explained, a, b)
def cached(key, path, cam, episode, info):
    if "/survey/" in path: z = np.load(path, allow_pickle=True).item(); feats, rec = devset.features(z["id"]), devset.recordings(z, cam); root = f"https://huggingface.co/datasets/{z['id']}/resolve/{z['sha']}"
    else: z = np.load(path, allow_pickle=True).item(); feats, rec, root = z["features"], recordings(z, cam), z["root"]
    sig, rep = pick(candidates(feats), rec); eps = [Episode(r["name"], r["flow"], r["frame_times"], sig.build(r["log_times"], r["columns"])) for r in rec]
    t = max((trace(eps, rep, r.name) for r in rep.readings if r.sure), key=lambda t: window(t, z["fps"])[2]); name = t["reading"].name; d = Dataset(z["id"], root); d.info = json.loads(d._read("meta/info.json")); row = next(r for r in d.rows([cam]) if r.index == int(name)); file, start = row.videos[cam]
    def frames():
        with av.open(d.locate(file)) as c:
            s = c.streams.video[0]
            if start > 0.5: c.seek(int((start - 0.01) / s.time_base), stream=s)
            for f in c.decode(s):
                if float(f.pts * s.time_base) >= start - 0.4 / z["fps"]: yield f.to_ndarray(format="rgb24")
    def limited():
        for i, f in enumerate(frames()):
            if i > 1200: return
            yield f
    save(key, t, z["fps"], limited(), rep, info | dict(dataset=z["id"]))
def abc():
    files = [p for p in sorted(glob.glob(devset.LAB + "/mcap/*.mcap")) if not p.endswith("/a.mcap")]; R = [abc_study.raw(p) for p in files]
    best = None
    for side in ("left", "right"):
        eps = [Episode(r["name"], r[side + "_flow"], r[side + "_tc"], JointLog.build(r[side + "_ts"], r[side + "_q"])) for r in R]; rep = measure(eps)
        for r in rep.readings:
            if r.sure and len(r.name) < 60 and (t := trace(eps, rep, r.name)) and len(t["video"]) > 290 and (best is None or window(t, 30)[2] > best[0]): best = (window(t, 30)[2], side, rep, t)
    _, side, rep, t = best; name = t["reading"].name
    from mcap.reader import make_reader
    from mcap_protobuf.decoder import DecoderFactory
    codec = av.CodecContext.create("h264", "r"); chunks = [d.data for _, _, _, d in make_reader(open(next(p for p in files if name in p), "rb"), decoder_factories=[DecoderFactory()]).iter_decoded_messages(topics=[f"/{side}-wrist-camera"])][:900]
    save("abc", t, 30.0, (f.to_ndarray(format="rgb24") for c in chunks for f in codec.decode(av.Packet(c))), rep, dict(dataset="XDOF/ABC-130k", task=name.replace("_", " ")))
if __name__ == "__main__":
    S = devset.LAB + "/survey/"; which = sys.argv[1]
    if which == "abc": abc()
    if which == "so100": cached("so100", S + "lerobot__svla_so100_pickplace.npy", "observation.images.wrist", None, dict(task="pick and place"))
    if which == "droid": cached("droid", S + "lerobot__droid_1.0.1.npy", "observation.images.wrist_left", None, dict(task=""))
    if which == "umi": cached("umi", HERE + "/cache_ego/murobotics__handumi-towel-raw-562.npy", "observation.images.left", None, dict(task="fold a towel"))
