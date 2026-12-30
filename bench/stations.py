"""Station type of each sampled ABC-130k episode, from the shape of the picture inside the 224 x 224 letterbox."""
import glob, json, os
import numpy as np
LAB = os.environ.get("WRISTWATCH_LAB", "lab"); out = {}
for p in sorted(glob.glob(LAB + "/abc/*.npy")):
    for e in np.load(p, allow_pickle=True).item()["eps"]:
        bar = int(np.argmax(e["cam"]["observation.images.left_wrist"][3].astype(float).mean(1) > 8)); out[str(e["ep"])] = {6: "4:3", 7: "4:3", 10: "16:10"}.get(bar, "16:9")
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_stations.json"), "w")); print({k: list(out.values()).count(k) for k in set(out.values())})
