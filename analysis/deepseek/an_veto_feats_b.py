"""AN-VETO step 1 (instrument B): per-row veto features on the 307 real SIM final-25 lists.

Reads the an_hedge_b_warm.json dump (shipped-merge lists) plus the real rank_rows lists and the
an_slots anchors, and re-derives the analog vote score of every base row and of the vote's top
new keys -- the quantities a rank-1 override has to compare. No window scan is needed: the vote
score of a structure is max_j mc_j**4 * Tanimoto(structure, anchor_j) over the 5 anchors.

Emits work/an_veto_b_warm.json.

Run: py -3.14 -X utf8 analysis/deepseek/an_veto_feats_b.py
"""
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"

sys.path.insert(0, str(ROOT / "analysis/formulainj/_frozen/cells"))
from f47 import canonicalize_smiles_to_ik14  # noqa: E402

from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


@lru_cache(maxsize=200000)
def _metric(smi):
    return canonicalize_smiles_to_ik14(smi)


def fp(smi):
    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return gen.GetFingerprintAsNumPy(m).astype(np.float64)


def tan(a, b):
    if a is None or b is None:
        return None
    inter = float(a @ b)
    na, nb = float(a.sum()), float(b.sum())
    if na + nb <= 0:
        return 0.0
    return inter / (na + nb - inter)


def feat(smi, anchors):
    f = fp(smi)
    if f is None:
        return None
    row = []
    for mc, afp in anchors:
        t = tan(f, afp)
        row.append((float(mc), float(t if t is not None else 0.0)))
    s = [mc ** 4 * t for mc, t in row]
    a = int(np.argmax(s))
    return dict(score=float(s[a]), a_mc=row[a][0], a_tan=row[a][1], tan_top1=row[0][1],
                anchor=a)


def main():
    d = json.loads((W / "an_hedge_b_warm.json").read_text(encoding="utf-8"))
    rows = [r for r in d["rows"] if r.get("status") == "ok"]

    nb = pd.read_parquet(W / "an_slots_nb_warm.parquet")
    anc_raw = {}
    for r in nb.itertuples(index=False):
        anc_raw.setdefault(str(r.key), []).append((float(r.modcos), str(r.smiles)))

    rk = pd.concat([pd.read_parquet(ROOT / f"work/out_v66-sim{k}/rank_rows.parquet").assign(shard=k)
                    for k in range(3)], ignore_index=True)
    base = {}
    for mid, g in rk.groupby("mid"):
        g = g[g.final_rank <= 25].sort_values("final_rank")
        base[str(mid)] = [str(s) for s in g.smiles]

    out = []
    for r in rows:
        key = str(r["key"])
        b = base.get(key)
        if not b or key not in anc_raw:
            continue
        anchors = sorted(anc_raw[key], key=lambda x: -x[0])
        afps = [(mc, fp(s)) for mc, s in anchors]
        afps = [(mc, f) for mc, f in afps if f is not None]
        if not afps:
            continue
        bids = [_metric(s) for s in b]
        tr = 0
        if r.get("truth_id") in bids:
            tr = bids.index(r["truth_id"]) + 1
        brow = [feat(s, afps) for s in b]
        cands = []
        for j, smi in enumerate(r["merged25"]):
            if j >= len(r["kinds"]) or r["kinds"][j] != "new":
                continue
            if j == 0:
                continue          # rank 1 is base in the shipped merge
            f = feat(smi, afps)
            if f is None:
                continue
            cands.append(dict(metric=_metric(smi), smiles=smi, **f))
        out.append(dict(key=key, base25=b, base_ids=bids, base_score=[x["score"] if x else None
                                                                     for x in brow],
                        base_a_mc=[x["a_mc"] if x else None for x in brow],
                        base_a_tan=[x["a_tan"] if x else None for x in brow],
                        base_tan_top1=[x["tan_top1"] if x else None for x in brow],
                        truth_id=r["truth_id"], truth_rank_base=tr, truth_rank_shipped=int(r["truth_rank"]),
                        n_anchor=len(afps), top1_mc=float(afps[0][0]), cands=cands))

    print("rows", len(out), "with cands", sum(1 for r in out if r["cands"]))
    r1 = np.array([r["truth_rank_base"] for r in out], float)
    print("base top1", float((r1 == 1).mean()), "base mrr25",
          float(np.where((r1 >= 1) & (r1 <= 25), 1 / np.maximum(r1, 1), 0).mean()),
          "absent(base)", int((r1 == 0).sum()))
    (W / "an_veto_b_warm.json").write_text(json.dumps(dict(n=len(out), rows=out), indent=1),
                                            encoding="utf-8")
    print("saved", W / "an_veto_b_warm.json")


if __name__ == "__main__":
    main()
