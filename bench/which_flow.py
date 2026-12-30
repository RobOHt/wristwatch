"""Which way of reading motion from pictures? Same estimator, same 39 DROID recordings (3 per lab), error against the hardware stamps."""
import glob, json, os, sys, time
import cv2, numpy as np
from scipy.spatial.transform import Rotation
from wristwatch import Episode, PoseLog, measure
from wristwatch.flow import read_gray, shrink
LAB = os.environ.get("WRISTWATCH_LAB", "lab"); HERE = os.path.dirname(os.path.abspath(__file__))
def grid(f): return np.concatenate([np.median(c.reshape(-1, f.shape[-1]), 0) for r in np.array_split(f, 4, 0) for c in np.array_split(r, 6, 1)])
def dis(width, preset):
    d = cv2.DISOpticalFlow_create(preset); return lambda G: np.array([grid(d.calc(shrink(a, width), shrink(b, width), None)) for a, b in zip(G, G[1:])])
def farneback(G): S = [shrink(g) for g in G]; return np.array([grid(cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)) for a, b in zip(S, S[1:])])
def difference(G): S = [shrink(g) for g in G]; return np.array([grid(cv2.absdiff(a, b)[..., None].astype(float)) for a, b in zip(S, S[1:])])
def raft():
    import torch
    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
    dev = "mps" if torch.backends.mps.is_available() else "cpu"; net = raft_small(weights=Raft_Small_Weights.DEFAULT).eval().to(dev)
    def go(G):
        S = np.stack([cv2.resize(g, (256, 144), interpolation=cv2.INTER_AREA) for g in G]); x = torch.tensor(S)[:, None].repeat(1, 3, 1, 1).float() / 127.5 - 1; out = []
        with torch.no_grad():
            for i in range(0, len(x) - 1, 32): out += [grid(f) for f in net(x[i : i + 33][:-1].to(dev), x[i + 1 : i + 33].to(dev), num_flow_updates=8)[-1].permute(0, 2, 3, 1).cpu().numpy()]
        return np.array(out)
    return go
METHODS = {"frame difference": lambda: difference, "Farneback, 256 px": lambda: farneback, "DIS medium, 128 px": lambda: dis(128, cv2.DISOPTICAL_FLOW_PRESET_MEDIUM), "DIS ultrafast, 256 px": lambda: dis(256, cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST), "DIS medium, 256 px (used)": lambda: dis(256, cv2.DISOPTICAL_FLOW_PRESET_MEDIUM), "RAFT small, 256 px, GPU": raft}
if __name__ == "__main__":
    name = list(METHODS)[int(sys.argv[1])]; f = METHODS[name](); labs = {}
    for d in sorted(glob.glob(LAB + "/droid/*/")):
        z = HERE + f"/cache/droid/{os.path.basename(d.rstrip('/'))}.npz"
        if os.path.exists(z) and len(labs.setdefault(os.path.basename(d.rstrip("/")).split("+")[0], [])) < 3 and len(np.load(z)["flow"]) > 60: labs[os.path.basename(d.rstrip("/")).split("+")[0]].append((d, z))
    eps, spent, pairs = {}, 0.0, 0
    for lab, items in labs.items():
        for d, z in items:
            z = np.load(z); G = [shrink(g, 640) for g in read_gray(d + "wrist.mp4", count=400)]; t = time.time(); F = f(G); spent += time.time() - t; pairs += len(F); t0 = z["received"][0]; n = min(len(F) + 1, len(z["received"]))
            eps.setdefault(lab, []).append(Episode(d, F.astype(np.float32) + (1e-3 if name.startswith("frame") else 0), z["received"][:n] - t0, PoseLog.build(z["state"] - t0, z["pose"][:, :3], Rotation.from_euler("xyz", z["pose"][:, 3:]))))
    R = [r for e in eps.values() for r in measure(e).readings]; s = [r for r in R if r.sure]; o = np.array([r.offset_ms for r in s]) if s else np.array([np.nan])
    row = dict(method=name, episodes=len(R), sure=len(s), median=round(float(np.median(o)), 1), p90=round(float(np.percentile(np.abs(o), 90)), 1), explained=round(float(np.median([r.explained for r in R])), 2), ms_per_frame=round(1000 * spent / pairs, 2)); print(json.dumps(row)); json.dump(row, open(f"{HERE}/results_flow_{sys.argv[1]}.json", "w"))
