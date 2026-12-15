"""Independent arithmetic checks and list-order sensitivity for n1_leakfree.py."""
import json
from collections import Counter
from pathlib import Path

import numpy as np

import n1_leakfree as n

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "analysis/deepseek/work"
saved = json.loads((W / "n1_leakfree.json").read_text())
R = {r["name"]: r for r in saved["results"]}
for r in R.values():
    assert r["fires"] == r["fix"] + r["hurt"] + r["neutral"]
    assert r["draws"] == 2000
    assert abs(r["half0"] + r["half1"] - r["units"]) < 1e-5
    assert abs(sum(x["delta"] for x in r["fire_rows"]) - r["units"]) < 1e-5
assert R["r2d >=3/4 total"]["fires"] == R["r2b 4/4 nonweak [M+H]+"]["fires"] + R["r2d 3/4-only add-on"]["fires"]
assert abs(R["r2d >=3/4 total"]["units"] - R["r2b 4/4 nonweak [M+H]+"]["units"] - R["r2d 3/4-only add-on"]["units"]) < 1e-5
assert abs(R["r2x total"]["units"] - R["r2d >=3/4 total"]["units"] - R["r2w 4/4 weak add-on"]["units"]) < 1e-5

# Explicit MRR move checks, including an intermediate-truth demotion for a rank-4 ISV move.
d = dict(S=["a", "b", "c", "d"], keys=["A", "B", "C", "D"], t=1)
assert n.delta_for(d, 2) == -0.5
d["t"] = 2
assert n.delta_for(d, 2) == 0.5
assert abs(n.delta_for(d, 4) - (1 / 3 - 1 / 2)) < 1e-12
d["t"] = 3
assert abs(n.delta_for(d, 4) - (1 / 4 - 1 / 3)) < 1e-12
d["t"] = 4
assert abs(n.delta_for(d, 4) - (1.0 - 1 / 4)) < 1e-12

c41 = n.load_c41()
out = {}
for mode in ("nnpop", "nnonly", "san"):
    Q, _ = n.load_lists(c41, mode)
    n.prepare_votes(Q, c41)
    nonweak = lambda d: d["has_mh"] and not d["weak"] and len(d["S"]) >= 2
    weak = lambda d: d["has_mh"] and d["weak"] and len(d["S"]) >= 2
    valid = lambda d: d["rank2_valid"] and d["fused_margin"] > 0
    b, _ = n.select_fires(Q, lambda d: valid(d) and d["votes"] == 4, 15, nonweak)
    d3, _ = n.select_fires(Q, lambda d: valid(d) and d["votes"] == 3, 30, nonweak)
    dd, _ = n.select_fires(Q, lambda d: valid(d) and d["votes"] >= 3, 30, nonweak)
    w, _ = n.select_fires(Q, lambda d: valid(d) and d["votes"] == 4, 15, weak)
    xx = dd + w
    by = {x["qk"]: x for x in Q}
    def summ(fires):
        ds = [n.delta_for(by[x["qk"]], 2) for x in fires]
        return dict(fires=len(fires), fix=sum(x > 0 for x in ds), hurt=sum(x < 0 for x in ds),
                    units=round(float(sum(ds)), 6),
                    half0=round(float(sum(n.delta_for(by[x["qk"]], 2) for x in fires if x["h"] == 0)), 6),
                    half1=round(float(sum(n.delta_for(by[x["qk"]], 2) for x in fires if x["h"] == 1)), 6),
                    qk=[x["qk"] for x in fires])
    out[mode] = dict(r2b=summ(b), r2d3=summ(d3), r2d=summ(dd), r2w=summ(w), r2x=summ(xx),
                     vote_counts={str(k): v for k, v in Counter((x["weak"], x["votes"], x["rank2_valid"], x["fused_margin"] > 0)
                                                                 for x in Q if x["has_mh"]).items()})
    if mode == "nnpop":
        for label, fires, name in ((b, b, "r2b 4/4 nonweak [M+H]+"), (d3, d3, "r2d 3/4-only add-on"),
                                   (dd, dd, "r2d >=3/4 total"), (w, w, "r2w 4/4 weak add-on")):
            assert [x["qk"] for x in label] == [x["qk"] for x in R[name]["fire_rows"]]

(W / "n1_validation.json").write_text(json.dumps(out, indent=1), encoding="utf8")
print(json.dumps(out, indent=1))
print("ALL CHECKS PASSED")
