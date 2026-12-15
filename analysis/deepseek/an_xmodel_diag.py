"""AN-XMODEL step 2: diagnostics on the family-disagreement population.

For each family F (e1 = engine-1 neural pipeline, e2 = engine-2 two-ranker, pc = PubChem popularity,
gl = GLACIER): fired = F's rank-1 exists and differs from the shipped rank-1. Reports
P(F pick = truth | fired), P(ship = truth | fired), where the pick sits today (submitted rank),
P(truth at rank 2 today | fired) (reverse risk), and who owns rank 2 on fired rows.
Split by the an_hedge md5 halves; all descriptive here, no arm choice yet.
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

W = Path(__file__).parent / "work"
D = json.loads((W / "an_xmodel_bench.json").read_text(encoding="utf-8"))
rows = D["rows"]
NAMES = {"e1": "engine-1 (neural pipeline)", "e2": "engine-2 (two-ranker)",
         "pc": "PubChem popularity", "gl": "GLACIER"}


def mrr(rs):
    return float(np.mean([1 / r["truth_rank"] if r["truth_rank"] > 0 else 0.0 for r in rs]))


print(f"bench n={len(rows)} ship MRR@25={mrr(rows):.5f} top1={np.mean([r['truth_rank']==1 for r in rows]):.4f}")
for h in ("fit", "test"):
    rs = [r for r in rows if r["half"] == h]
    print(f"  {h}: n={len(rs)} MRR={mrr(rs):.5f}")

for fam in ("e1", "e2", "pc", "gl"):
    fired = [r for r in rows if r["picks"][fam] and r["picks"][fam]["smiles"] != r["ship"][0]]
    agree = [r for r in rows if r["picks"][fam] and r["picks"][fam]["smiles"] == r["ship"][0]]
    nopick = [r for r in rows if not r["picks"][fam]]
    if not fired:
        print(f"\n== {NAMES[fam]}: no fired rows")
        continue
    p_pick = np.mean([r["picks"][fam]["is_truth"] for r in fired])
    p_ship = np.mean([r["truth_rank"] == 1 for r in fired])
    p_t2 = np.mean([r["truth_rank"] == 2 for r in fired])
    p_any = np.mean([r["truth_rank"] > 0 for r in fired])
    pos = Counter(r["picks"][fam]["sub_rank"] for r in fired)
    pos_truth = Counter(r["picks"][fam]["sub_rank"] for r in fired if r["picks"][fam]["is_truth"])
    out = sum(v for k, v in pos.items() if k == 0)
    # who owns rank 2 today on fired rows
    own2 = Counter()
    for r in fired:
        if r["truth_rank"] == 2:
            own2["TRUTH"] += 1
            continue
        tag = "none-of-the-families"
        for f2 in ("e1", "e2", "pc", "gl"):
            p2 = r["picks"].get(f2)
            if p2 and len(r["ship"]) >= 2 and p2["smiles"] == r["ship"][1]:
                tag = f2
                break
        own2[tag] += 1
    print(f"\n== {NAMES[fam]}: agree {len(agree)}, fired {len(fired)}, no pick {len(nopick)}")
    print(f"   P(pick=truth|fired)={p_pick:.4f}  P(ship=truth|fired)={p_ship:.4f}  "
          f"P(truth@2|fired)={p_t2:.4f}  P(truth in list|fired)={p_any:.4f}")
    print(f"   pick position today: {dict(sorted(pos.items()))}  (0 = outside the 25: {out})")
    print(f"   pick position when pick=truth (n={sum(pos_truth.values())}): {dict(sorted(pos_truth.items()))}")
    print(f"   who owns rank 2 today on fired rows: {dict(own2.most_common())}")
    for h in ("fit", "test"):
        fh = [r for r in fired if r["half"] == h]
        if fh:
            print(f"   {h}: n={len(fh)} P(pick=truth)={np.mean([r['picks'][fam]['is_truth'] for r in fh]):.4f} "
                  f"P(ship=truth)={np.mean([r['truth_rank']==1 for r in fh]):.4f}")

# multi-family consensus: does any non-ship candidate get picked by >1 family?
print("\n== consensus loser (same non-ship candidate picked by several families)")
multi = [r for r in rows if len({f for f in ("e1", "e2", "pc", "gl")
                                if r["picks"][f] and r["picks"][f]["smiles"] != r["ship"][0]}) >= 2]
same = [r for r in multi if len({r["picks"][f]["smiles"] for f in ("e1", "e2", "pc", "gl")
                                 if r["picks"][f] and r["picks"][f]["smiles"] != r["ship"][0]}) == 1]
print(f"molecules with >=2 families disagreeing: {len(multi)}; all disagreeing families pick the SAME candidate: {len(same)}")
if same:
    cands = [next(r["picks"][f] for f in ("e1", "e2", "pc", "gl")
                  if r["picks"][f] and r["picks"][f]["smiles"] != r["ship"][0]) for r in same]
    print(f"   P(consensus pick=truth)={np.mean([c['is_truth'] for c in cands]):.4f}")
    print(f"   consensus pick position today: {dict(sorted(Counter(c['sub_rank'] for c in cands).items()))}")
    print(f"   P(ship=truth)={np.mean([r['truth_rank']==1 for r in same]):.4f}  P(truth@2)={np.mean([r['truth_rank']==2 for r in same]):.4f}")
