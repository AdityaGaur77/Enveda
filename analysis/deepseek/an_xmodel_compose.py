"""AN-XMODEL step 4: composition with the shipped AN-HEDGE rule, in deployment order.

The hedge (an_hedge_cell.py) acts on the analog-MERGED lists; running its gate on raw lists
(the previous quick check) is a different rule. Deployment order in a future notebook:
fusion list -> xmodel insert (this task) -> analog 5-slot merge -> hedge swap.
The hedge dump (work/an_hedge_b_warm.json, 307 molecules) stores merged25 + kinds + ids25 +
truth_id, which gives a SMILES -> metric-id map and the inserted 'new' candidates, so the whole
composition replays without re-canonicalizing anything.
"""
import json
from pathlib import Path

import numpy as np

W = Path(__file__).parent / "work"
B = {r["mid"]: r for r in json.loads((W / "an_xmodel_bench.json").read_text(encoding="utf-8"))["rows"]}
H = json.loads((W / "an_hedge_b_warm.json").read_text(encoding="utf-8"))["rows"]


def merge(base, new, positions=(2, 4, 6, 8, 10)):
    """an_hedge_b_dump.merge verbatim."""
    out, bi, ni = [], 0, 0
    pset = {p: j for j, p in enumerate(positions[:len(new)])}
    for rank in range(1, 25 + len(new) + 1):
        if rank in pset:
            out.append(("new", ni))
            ni += 1
        elif bi < len(base):
            out.append(("base", bi))
            bi += 1
        if len(out) >= 25 and ni >= len(new) and bi >= len(base):
            break
    seen, smis = set(), []
    for kind, idx in out:
        smi = new[idx] if kind == "new" else base[idx]
        if smi in seen:
            continue
        seen.add(smi)
        smis.append(smi)
    return smis[:25]


_GEN = {}
def fp(smi):
    if "g" not in _GEN:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import rdFingerprintGenerator
        RDLogger.DisableLog("rdApp.*")
        _GEN["g"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        _GEN["Chem"] = Chem
    from rdkit import DataStructs
    m = _GEN["Chem"].MolFromSmiles(str(smi))
    if m is None:
        return None
    _GEN["Chem"].RemoveStereochemistry(m)
    return _GEN["g"].GetFingerprint(m)


def hedge_swap(lst):
    if len(lst) < 3:
        return None
    from rdkit import DataStructs
    f0, f1 = fp(lst[0]), fp(lst[1])
    if f0 is None or f1 is None or DataStructs.TanimotoSimilarity(f0, f1) < 0.55:
        return None
    for j in range(2, min(10, len(lst))):
        fj = fp(lst[j])
        if fj is not None and DataStructs.TanimotoSimilarity(f0, fj) < 0.5:
            out = list(lst)
            out[1], out[j] = out[j], out[1]
            return out
    return None


def xmodel_ins2(ship, pick):
    if pick is None or pick == ship[0] or pick not in ship:
        return None
    p = ship.index(pick)
    if p == 1:
        return None
    out = [s for s in ship if s != pick]
    out.insert(1, pick)
    return out[:25]


def truth_rank_of(lst, idmap, tid, fallback_raw_rank):
    for i, s in enumerate(lst, 1):
        if idmap.get(s) == tid:
            return i
    return 0


rows = []
for h in H:
    if h.get("status") != "ok":        # an_hedge protocol: arms act only where the overlay inserted
        continue
    mid = str(h["key"])
    b = B.get(mid)
    if b is None:
        continue
    idmap = dict(zip(h["merged25"], h["ids25"]))
    tid = h["truth_id"]
    new = [s for s, k in zip(h["merged25"], h["kinds"]) if k == "new"]
    raw = b["ship"]
    pick = b["picks"]["e1"]["smiles"] if b["picks"]["e1"] else None
    rr_raw = b["truth_rank"]
    assert rr_raw == h["truth_rank"] or rr_raw == truth_rank_of(raw, idmap, tid, None), mid
    xm = xmodel_ins2(raw, pick)
    mg_a = merge(raw, new)                 # shipped plan: analog merge
    hd_a = hedge_swap(mg_a) or mg_a
    mg_b = merge(xm or raw, new)           # xmodel -> analog merge
    hd_b = hedge_swap(mg_b) or mg_b
    rows.append(dict(
        mid=mid, half=b["half"], raw_rank=rr_raw,
        rank_m=truth_rank_of(mg_a, idmap, tid, None),
        rank_a=truth_rank_of(hd_a, idmap, tid, None),
        rank_b=truth_rank_of(hd_b, idmap, tid, None),
        pick_pushed=int(xm is not None and mg_b[1] != pick),
        pick_at2_b=int(xm is not None and len(mg_b) > 1 and mg_b[1] == pick),
        hedge_fires_a=int(hedge_swap(mg_a) is not None),
        hedge_fires_b=int(hedge_swap(mg_b) is not None),
        n_new=len(new),
    ))

rr = lambda k: np.array([1.0 / r[k] if r[k] > 0 else 0.0 for r in rows])
d_m = rr("rank_m") - rr("raw_rank")      # analog merge alone vs raw
d_a = rr("rank_a") - rr("rank_m")        # hedge vs merged  (the an_hedge comparison)
d_b = rr("rank_b") - rr("rank_m")        # xmodel->merge->hedge vs merged
d_ba = rr("rank_b") - rr("rank_a")       # paired: what xmodel adds on top of merge+hedge


def ci(d):
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(d), size=(10000, len(d)))
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    return lo, hi


def rep(name, d):
    lo, hi = ci(d)
    print(f"{name:34s} n={len(d)} dMRR={d.mean():+.5f} [{lo:+.5f}, {hi:+.5f}] "
          f"W/L/T={int((d>1e-12).sum())}/{int((d<-1e-12).sum())}/{int((abs(d)<=1e-12).sum())}")


print(f"composition bench n={len(rows)} (molecules with analog anchors, of 348)")
rep("analog merge alone vs raw", d_m)
rep("hedge vs merged (an_hedge check)", d_a)
rep("xmodel->merge->hedge vs merged", d_b)
rep("B - A (paired: xmodel on top)", d_ba)
print("xmodel promoted pick then pushed off rank 2 by the slot-2 analog insert:",
      sum(r["pick_pushed"] for r in rows), "of", sum(1 for r in rows if xmodel_ins2(B[str(r['mid'])]['ship'], B[str(r['mid'])]['picks']['e1']['smiles'] if B[str(r['mid'])]['picks']['e1'] else None) is not None), "xmodel-fired")
print("after merge+hedge, pick back at rank 2:", sum(r["pick_at2_b"] for r in rows))
print("hedge fires: plan A", sum(r["hedge_fires_a"] for r in rows), "| plan B", sum(r["hedge_fires_b"] for r in rows))
json.dump(rows, open(W / "an_xmodel_compose.json", "w"), indent=1)
print("saved", W / "an_xmodel_compose.json")
