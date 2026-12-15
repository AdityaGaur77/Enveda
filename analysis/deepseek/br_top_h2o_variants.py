"""Fit/test diagnostic for bounded dehydration-rescue geometries, not a GO result by itself."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from br_top_h2o_evaluate import zscores, rr_for

R = Path(r"C:/Users/adity/Downloads/Enveda")
W = R / "analysis/deepseek/work"
q = pd.read_parquet(W / "br_top_h2o_queries.parquet").set_index("key", drop=False)
score = pd.read_pickle(W / "br_top_h2o_scores.pkl")
oh_map = pd.read_pickle(W / "br_top_h2o_oh.pkl")


def choose(name, order, oh):
    if len(order) < 2:
        return None
    lead = order[0]
    if name == "strict_r2":
        return int(order[1]) if oh[lead] == 0 and oh[order[1]] > 0 else None
    if name == "first5_zero":
        if oh[lead] != 0:
            return None
        for j in order[1:5]:
            if oh[j] > 0:
                return int(j)
        return None
    if name == "max5_zero":
        if oh[lead] != 0:
            return None
        js = list(order[1:5])
        j = max(js, key=lambda x: (oh[x], -int(np.flatnonzero(order == x)[0]))) if js else None
        return int(j) if j is not None and oh[j] > 0 else None
    if name == "r2_more":
        return int(order[1]) if oh[order[1]] > oh[lead] else None
    if name == "max5_more":
        js = list(order[1:5])
        if not js:
            return None
        j = max(js, key=lambda x: (oh[x], -int(np.flatnonzero(order == x)[0])))
        return int(j) if oh[j] > oh[lead] else None
    raise ValueError(name)


def eval_arm(data, name, indices=None):
    vals = []
    for r in data:
        order = np.argsort(-np.nan_to_num(r["z"], nan=-np.inf), kind="stable")
        base = rr_for(order, r["z"], r["truth_i"])
        chal = choose(name, order, r["oh"])
        arm_order = order.copy()
        if chal is not None:
            a = int(np.flatnonzero(order == r["truth_i"])[0])
            b = int(np.flatnonzero(order == chal)[0])
            arm_order[0], arm_order[b] = arm_order[b], arm_order[0]
        arm = rr_for(arm_order, r["z"], r["truth_i"])
        bp = int(np.flatnonzero(order == r["truth_i"])[0]) + 1
        ap = int(np.flatnonzero(arm_order == r["truth_i"])[0]) + 1
        vals.append(dict(qk=r["qk"], half=r["half"], base=base, arm=arm, fire=chal is not None,
                         rescue=bp > 1 and ap == 1, break_=bp == 1 and ap > 1, bp=bp, ap=ap))
    if indices is not None:
        vals = [vals[i] for i in indices]
    if not vals:
        return {}
    d = np.array([v["arm"] - v["base"] for v in vals])
    return dict(n=len(vals), fires=sum(v["fire"] for v in vals), rescues=sum(v["rescue"] for v in vals),
                breaks=sum(v["break_"] for v in vals), delta=float(d.mean()), units=float(d.sum()),
                base_mrr=float(np.mean([v["base"] for v in vals])), arm_mrr=float(np.mean([v["arm"] for v in vals])),
                fit_delta=float(np.mean([v["arm"] - v["base"] for v in vals if v["half"] == "fit"])) if any(v["half"] == "fit" for v in vals) else None,
                test_delta=float(np.mean([v["arm"] - v["base"] for v in vals if v["half"] == "test"])) if any(v["half"] == "test" for v in vals) else None)


data = []
for r in score["rows"]:
    qk = str(r["qk"])
    keys = [str(k) for k in r["keys"]]
    if qk not in keys:
        continue
    z = zscores(r["san"])
    if not np.isfinite(np.asarray(r["san"], float)[keys.index(qk)]):
        continue
    data.append(dict(qk=qk, half="fit" if int(hashlib.md5(qk.encode()).hexdigest(), 16) % 2 == 0 else "test",
                     z=z, oh=np.asarray(oh_map[qk], int), truth_i=keys.index(qk)))

names = ["strict_r2", "first5_zero", "max5_zero", "r2_more", "max5_more"]
out = {name: eval_arm(data, name) for name in names}
best = max(names, key=lambda name: out[name]["fit_delta"])
out["fit_selected"] = dict(name=best, test=out[best]["test_delta"], test_breaks=out[best]["breaks"], test_rescues=out[best]["rescues"])
base_pos = []
for r in data:
    order = np.argsort(-np.nan_to_num(r["z"], nan=-np.inf), kind="stable")
    base_pos.append(int(np.flatnonzero(order == r["truth_i"])[0]) + 1)
out["baseline_rank_counts"] = {f"top{k}": int(sum(p <= k for p in base_pos)) for k in (1, 2, 5, 25, 100, 300, 2000)}
json.dump(out, open(W / "br_top_h2o_variants.json", "w"), indent=1)
print(json.dumps(out, indent=1))
