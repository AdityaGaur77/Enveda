"""Fusion sweep on the leak-free isomer bench (1,475 molecules, truth included).

Proxy: candidate list = PubChem tier ranked by the popularity prior `pop`; re-scorers = GLACIER and MetFrag-lite
features. What is exact: the fusion arithmetic (gl_fuse.rerank_multi) and the rank-1/rank-2 bookkeeping.
What is a proxy: the base ranker, the candidate list and (partly) the ICEBERG stand-in.

Usage: py -3.14 -X utf8 analysis/deepseek/p514_bench2.py [--topn 25] [--out f.json]
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
sys.path.insert(0, str(ROOT / "ext" / "ahmedberatozer__casmi26-glacier"))
import gl_fuse  # noqa: E402


def build(topn):
    df = pd.read_parquet(ROOT / "work/isobench/features.parquet")
    extra = json.loads((ROOT / "work/isobench/scores_glacier_all.json").read_text())
    for k, d in extra.items():
        df[k] = [d.get(a, {}).get(b) for a, b in zip(df.mid, df.smiles)]
        df[k] = pd.to_numeric(df[k], errors="coerce")
    df = df[df["pop"].notna()]
    cols = ["pop", "glacier", "glacier_stock", "glacier_ft2", "glacier_ft2_all", "glacier_mix", "metfrag"]
    mols = []
    for mid, g in df.groupby("mid", sort=False):
        if int(g.truth.sum()) < 1:
            continue
        g = g.sort_values("pop", ascending=False, kind="stable")
        n = min(topn, len(g))
        smis = list(g.smiles)[:n]
        fms = []
        for s in smis:
            m = Chem.MolFromSmiles(s)
            fms.append(rdMolDescriptors.CalcMolFormula(m) if m is not None else "<bad>")
        mols.append(dict(mid=mid, smis=smis, fms=fms, truth=int(g.truth.values.argmax()),
                         sc={c: dict(zip(g.smiles, [None if pd.isna(v) else float(v) for v in g[c]])) for c in cols}))
    return mols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topn", type=int, default=25)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    mols = build(a.topn)
    print(f"bench molecules {len(mols)}  topn {a.topn}  median cands {pd.Series([len(m['smis']) for m in mols]).median():.0f}")

    V = [
        ("kz        inv  .5/.5   t25 minc2", dict(base="inv", lam=(0.5, 0.5), cols=("glacier", "metfrag"), minc=2, lock=False)),
        ("lam .25/.25      sum 0.5", dict(base="inv", lam=(0.25, 0.25), cols=("glacier", "metfrag"), minc=2, lock=False)),
        ("lam .6/.6        sum 1.2", dict(base="inv", lam=(0.6, 0.6), cols=("glacier", "metfrag"), minc=2, lock=False)),
        ("lam .65/.65      sum 1.3", dict(base="inv", lam=(0.65, 0.65), cols=("glacier", "metfrag"), minc=2, lock=False)),
        ("lam .75/.75      sum 1.5", dict(base="inv", lam=(0.75, 0.75), cols=("glacier", "metfrag"), minc=2, lock=False)),
        ("lam 1.0/1.0      sum 2.0", dict(base="inv", lam=(1.0, 1.0), cols=("glacier", "metfrag"), minc=2, lock=False)),
        ("lam .35/.65      sum 1.0 gl"   , dict(base="inv", lam=(0.35, 0.65), cols=("glacier", "metfrag"), minc=2, lock=False)),
        ("lam .45/.85      sum 1.3 gl"   , dict(base="inv", lam=(0.45, 0.85), cols=("glacier", "metfrag"), minc=2, lock=False)),
        ("lam 1.0/.5       sum 1.5 ice"  , dict(base="inv", lam=(1.0, 0.5), cols=("glacier", "metfrag"), minc=2, lock=False)),
        ("lam .65/.35      sum 1.0 ice"  , dict(base="inv", lam=(0.65, 0.35), cols=("glacier", "metfrag"), minc=2, lock=False)),
        ("lam .85/.45      sum 1.3 ice"  , dict(base="inv", lam=(0.85, 0.45), cols=("glacier", "metfrag"), minc=2, lock=False)),
        ("lam .5/1.0       sum 1.5 gl"   , dict(base="inv", lam=(0.5, 1.0), cols=("glacier", "metfrag"), minc=2, lock=False)),
        ("flat base .5/.5  (pure vote)"  , dict(base="flat", lam=(0.5, 0.5), cols=("glacier", "metfrag"), minc=2, lock=False)),
        ("flat base .65/.65"            , dict(base="flat", lam=(0.65, 0.65), cols=("glacier", "metfrag"), minc=2, lock=False)),
        ("minc 3 (kz lams)"             , dict(base="inv", lam=(0.5, 0.5), cols=("glacier", "metfrag"), minc=3, lock=False)),
        ("lock rank 1 (kz lams)"        , dict(base="inv", lam=(0.5, 0.5), cols=("glacier", "metfrag"), minc=2, lock=True)),
        ("GL all-spectra instead (kz)"  , dict(base="inv", lam=(0.5, 0.5), cols=("glacier_mix", "metfrag"), minc=2, lock=False)),
        ("GL all-spectra .65/.65"       , dict(base="inv", lam=(0.65, 0.65), cols=("glacier_mix", "metfrag"), minc=2, lock=False)),
        ("GL only .5 (no 2nd scorer)"   , dict(base="inv", lam=(0.5,), cols=("glacier",), minc=2, lock=False)),
    ]
    res = []
    for name, cfg in V:
        tot, n1, up, down = 0.0, 0, 0, 0
        for m in mols:
            n = len(m["smis"])
            b = [1.0 / (i + 1) for i in range(n)] if cfg["base"] == "inv" else [1.0] * n
            cols = [m["sc"][c] for c in cfg["cols"]]
            if cfg["lock"]:
                o = gl_fuse.rerank_multi(m["smis"][1:], None, b[1:], m["fms"][1:], cols, list(cfg["lam"]),
                                         top_n=n - 1, min_covered=cfg["minc"])
                order = [0] + [1 + i for i in o]
            else:
                order = gl_fuse.rerank_multi(m["smis"], None, b, m["fms"], cols, list(cfg["lam"]),
                                             top_n=n, min_covered=cfg["minc"])
            t = m["truth"]
            if t < n:
                tot += 1.0 / (order.index(t) + 1)
            n1 += int(order[0] == t)
            up += int(order[0] == t and t != 0)
            down += int(order[0] != t and t == 0)
        res.append((name, tot / len(mols), n1, up, down))
        print(f"  {name:32s} MRR@25 {tot / len(mols):.4f}  rank1 {n1}  (rank1 fixed +{up} -{down})")

    kz_mrr, kz_n1 = res[0][1], res[0][2]
    print(f"\ndeltas vs kz rule (MRR {kz_mrr:.4f}, rank1 {kz_n1}/{len(mols)}):")
    for name, mrr, n1, _up, _dn in res[1:]:
        print(f"  {name:32s} dMRR {mrr - kz_mrr:+.4f}  drank1 {n1 - kz_n1:+d}")

    if a.out:
        Path(a.out).write_text(json.dumps([dict(name=n, mrr=m, rank1=r, fixed=u, broken=d)
                                          for n, m, r, u, d in res], indent=1))
        print("wrote", a.out)


if __name__ == "__main__":
    main()
