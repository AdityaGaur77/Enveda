"""AN-VETO: who would an 'overwhelming evidence' gate fire on? Top rows by each feature."""
import json
from pathlib import Path

import numpy as np

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")


def load(name):
    d = json.loads((W / name).read_text(encoding="utf-8"))
    return d["rows"]


def truth_key(r):
    return str(r.get("truth_id") if "truth_id" in r else r["key"])


def prep(r):
    c = r["cands"][0]
    b = [x for x in r["base_score"] if x is not None and np.isfinite(x)]
    mu, sd = (float(np.mean(b)), float(np.std(b))) if b else (0.0, 1.0)
    b1 = r["base_score"][0] if r["base_score"] else 0.0
    return dict(key=r["key"], base1=r["truth_rank_base"], truth=c["metric"] == truth_key(r) if "metric" in c
                else str(c["key"]) == truth_key(r), score=c["score"], b1=b1, mu=mu, sd=sd,
                z=(c["score"] - mu) / (sd + 1e-9), a_mc=c["a_mc"], a_tan=c["a_tan"],
                tan1=c["tan_top1"], top1=r["top1_mc"], nanc=r["n_anchor"])


def show(name):
    rows = [prep(r) for r in load(name) if r.get("cands")]
    print(f"\n=== {name} ({len(rows)} rows with candidate) ===")
    for feat in ("a_tan", "tan1", "a_mc", "z"):
        s = sorted(rows, key=lambda x: -x[feat])[:15]
        print(f"-- top 15 by {feat} --")
        print("key            base1 cand_truth score  base1s z      a_mc  a_tan  tan1  top1mc nanc")
        for x in s:
            print(f"{x['key'][:14]:14s} {x['base1']:>4}  {int(x['truth'])}  {x['score']:.3f} "
                  f"{x['b1'] if x['b1'] is not None else -1:.3f} {x['z']:5.1f}  {x['a_mc']:.3f} "
                  f"{x['a_tan']:.3f} {x['tan1']:.3f} {x['top1']:.3f} {x['nanc']}")


show("an_veto_b_warm.json")
show("an_veto_a_warm.json")
