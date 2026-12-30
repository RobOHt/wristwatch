"""Does the offset matter to a model? A small network predicts the picture's motion from the arm log, the core of any action-conditioned video model.

ABC-130k copy, both arms. Test episodes are held out. The correction uses only the station type (read from the shape of the picture)
and the median offset of the TRAINING episodes of that type, so nothing about a test episode's own clock is used.
A third argument tells the network the station type as an input: python bench/does_it_matter.py <window> <fold> told
"""
import glob, json, os, sys, time
import numpy as np, torch
from wristwatch import JointLog
LAB = os.environ.get("WRISTWATCH_LAB", "lab"); HERE = os.path.dirname(os.path.abspath(__file__))
TOLD = len(sys.argv) > 3  # tell the network which kind of station it is looking at
def station(thumb):  # letterbox bars in a 54 row thumbnail of the 224 x 224 picture: 16:10 stations have 10 rows, the others 7 or 11
    return "16:10" if int(np.argmax(thumb.astype(float).mean(1) > 8)) == 10 else "other"
def load():
    R = json.load(open(HERE + "/results_abc.json"))["copy"]; out = []
    for p in sorted(glob.glob(LAB + "/abc/*.npy")):
        for e in np.load(p, allow_pickle=True).item()["eps"]:
            r = R.get(str(e["ep"]))
            if r is None: continue
            st = station(e["cam"]["observation.images.left_wrist"][3])
            for k, s in enumerate(("left", "right")):
                out.append(dict(ep=e["ep"], station=st, arm=k, flow=e["cam"][f"observation.images.{s}_wrist"][0], q=e["num"]["observation.state"][:, 7 * k : 7 * k + 7].astype(float), offset=r[s]["offset"], sure=r[s]["sure"]))
    return out
def features(e, shift, window):
    n = len(e["flow"]); t = np.arange(len(e["q"])) * 1000 / 30; log = JointLog.build(t, e["q"]); X = []
    for w in window:
        a = t[:n] + shift + w * 1000 / 30; d, m = log.step(a, a + 1000 / 30); X.append(d * 100)
    return np.concatenate([*X, m, np.full((n, 1), e["arm"]), *([np.full((n, 1), e["station"] == "16:10")] if TOLD else [])], 1).astype(np.float32)
def run(train, test, shifts, window, seed):
    torch.manual_seed(seed); f = lambda E: (np.concatenate([features(e, shifts(e), window) for e in E]), np.concatenate([e["flow"] for e in E]))
    (X, Y), (U, V) = f(train), f(test); mu, sd = X.mean(0), X.std(0) + 1e-6; s = np.median(np.linalg.norm(Y, axis=1)) + 1e-3
    X, Y, U, V = (torch.tensor(a.astype(np.float32)) for a in ((X - mu) / sd, Y / s, (U - mu) / sd, V / s))
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 192), torch.nn.GELU(), torch.nn.Linear(192, 192), torch.nn.GELU(), torch.nn.Linear(192, Y.shape[1])); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3); steps = 1500; sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, steps)
    for _ in range(steps):
        i = torch.randint(len(X), (2048,)); loss = torch.nn.functional.huber_loss(net(X[i]), Y[i], delta=3.0); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    with torch.no_grad(): P = net(U)
    out, at = {}, 0
    err, tot = ((P - V) ** 2).sum(1).numpy(), (V**2).sum(1).numpy(); groups = {"all": [], "16:10": [], "other": []}
    for e in test:
        n = len(e["flow"]); groups["all"].append((at, at + n)); groups[e["station"]].append((at, at + n)); at += n
    for g, spans in groups.items():
        out[g] = [float(1 - err[a:b].sum() / (tot[a:b].sum() + 1e-6)) for a, b in spans]
    return out
if __name__ == "__main__":
    torch.set_num_threads(2); E = load(); eps = sorted({e["ep"] for e in E}); fold = int(sys.argv[2]) if len(sys.argv) > 2 else 0; order = np.random.default_rng(0).permutation(eps); test = set(order[fold::4].tolist())
    tr, te = [e for e in E if e["ep"] not in test], [e for e in E if e["ep"] in test]
    med = {s: float(np.median([e["offset"] for e in tr if e["station"] == s and e["sure"]])) for s in ("16:10", "other")}
    print("training medians", med, "arms", len(tr), len(te), "test 16:10:", sum(e["station"] == "16:10" for e in te))
    variants = dict(stored=lambda e: 0.0, one_shift=lambda e: med["other"], by_station=lambda e: med[e["station"]]); res = {}
    pick_window = int(sys.argv[1]) if len(sys.argv) > 1 else None
    for wname, window in (("this row only", [0]), ("this row and the 5 before", [-5, -4, -3, -2, -1, 0]), ("5 rows either side", list(range(-5, 6))))[slice(pick_window, None if pick_window is None else pick_window + 1)]:
        for v, sh in variants.items():
            r = [run(tr, te, sh, window, s) for s in range(1)]; res[f"{wname} | {v}" + (" | told" if TOLD else "")] = r[0]; print(f"{wname:28s} {v:11s}", {k: round(float(np.median(r[0][k])), 3) for k in r[0]}, flush=True)
    json.dump(dict(medians=med, results=res, train=len(tr), test=len(te)), open(HERE + f"/results_matter_{pick_window}_{fold}{'_told' if TOLD else ''}.json", "w"), indent=1)
