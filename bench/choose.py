"""Pick the held-out datasets by the rule in PROTOCOL.md."""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(__file__))
from wristwatch.signals import cameras, candidates
LAB = os.environ.get("WRISTWATCH_LAB", "lab")
FAKE = re.compile(r"sim|robocasa|libero|behavior|robotwin|challenge|mesa|demogen|dream|augment|synth|generated|isaac|robomme|metaworld|crosswam|maniskill|rlbench|calvin|cosmos|mimicgen|dexsuite|_mg|genie|test|oracle", re.I)
def main():
    here = os.path.dirname(__file__)
    dev = {line.strip() for line in open(f"{here}/dev.txt")}
    owners, out = {}, []
    for r in sorted(json.load(open(f"{LAB}/catalog.json")), key=lambda r: -r["dl"]):
        if r["id"] in dev or FAKE.search(r["id"] + str(r["robot"])) or (r["eps"] or 0) < 10 or (r["fps"] or 0) < 9:
            continue
        f = {k: dict(dtype="float32", shape=v[0], names=v[1]) for k, v in r["nums"].items()} | {c: dict(dtype="video") for c in r["cams"]}
        if not [c for c in cameras(f) if re.search("wrist|hand|gripper", c, re.I)] or not candidates(f):
            continue
        o = r["id"].split("/")[0]
        if owners.get(o, 0) >= 2:
            continue
        owners[o] = owners.get(o, 0) + 1
        out.append(r["id"])
    open(f"{here}/heldout.txt", "w").write("\n".join(out[:60]) + "\n")
    print(len(out)); print("\n".join(out[:60]))
main()
