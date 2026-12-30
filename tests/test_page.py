"""The sentences on the page and in the README quote rounded numbers. They must follow the result files."""

import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
D = json.loads((ROOT / "docs/data.json").read_text())
PAGE = (ROOT / "docs/index.html").read_text()
README = (ROOT / "README.md").read_text()


def share(window, way, group):
    return round(100 * D["matter"][f"{window} | {way} | told"][group]["median"])


def test_abc_sentences():
    g = D["abc"]["groups"]
    assert (
        round(g["4:3"]["median"], -1) == round(g["16:9"]["median"], -1) == 70
        and "about 70 ms" in PAGE
        and "about 70 ms" in README
    )
    assert round(g["16:10"]["median"]) == -16 and "about 16 ms" in PAGE and "about 16 ms" in README
    raw = D["abc"]["raw"]
    assert (
        (raw["files"], round(raw["median"])) == (18, 75)
        and "18 source recordings" in README
        and "about 75 ms off" in PAGE
    )
    assert D["gripper"]["median"] == 70


def test_readme_table():
    p, v, d, s = D["planted"], D["versus"], D["droid"], D["shares"]
    assert f"median +{d['median']} ms, 90% within {d['from_stamps']} ms" in README
    assert f"{p['n']} sure readings from {p['datasets']} of {p['tried']} held-out" in README
    assert f"median error {p['median']} ms, 95% within {p['p95']} ms" in README
    assert "found {}%, {}% and {}%".format(*(round(100 * g["found"]) for g in p["gaps"])) in README
    assert f"found {v['wristwatch']} with {v['false_wristwatch']} false alarms in {v['untouched']}" in README
    assert f"found {v['physlint']} with {v['false_physlint']}" in README
    assert f"{s['frame']} of {s['own']} public datasets" in README and f"in {s['video_late']} of those" in README
    assert s["frame"] - s["video_late"] == 1 and "In all but one of those" in PAGE
    assert f"{round(100 * D['abc']['covered'])}% of the time" in README


def test_training_sentences():
    one, many = "this row only", "5 rows either side"
    assert (
        f"explains {share(one, 'stored', 'other')}% of it" in README
        and f"and {share(one, 'by_station', 'other')}% with" in README
    )
    for group in ("other", "16:10"):
        assert abs(share(many, "by_station", group) - share(many, "stored", group)) <= 2
    assert share(one, "one_shift", "16:10") < share(one, "stored", "16:10")


def test_head_worn_and_simulated():
    rows = {r["id"]: r["cameras"] for r in D["survey"]}
    (ego,) = rows["Avcon/egocentric-skilled-trades-sample"]
    assert (ego["measured"], ego["of"], round(ego["median"])) == (6, 6, 13)
    assert rows["1006labs/so101-table-clean-mujoco"][0]["median"] == -0.6
