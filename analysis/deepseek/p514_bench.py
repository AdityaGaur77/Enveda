"""Measure the ICE+GL fusion arithmetic on the leak-free isomer bench (1,475 molecules).

Proxy caveat: the bench candidate list is the PubChem tier (~29/molecule) ranked by the popularity prior `pop`,
NOT our pipeline's final top 25. What is exact here is the fusion arithmetic (fuse._z / gl_fuse.rerank_multi) and the
same-formula group statistics; what is a proxy is the ranker score and the candidate list.

Usage: py -3.14 -X utf8 analysis/deepseek/p514_bench.py [--topn 25] [--out file]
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


def rr_at(order, truth_idx, k):
    """Reciprocal rank of truth_idx in the reordered list, 0 if outside k."""
    for pos, i in enumerate(order[:k]):
        if i == truth_idx:
            return 1.0 / (pos + 1)
    return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topn", type=int, default=25)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    df = pd.read_parquet(ROOT / "work/isobench/features.parquet")
    df = df[df["pop"].notna()]
    rows = []
    for f in ("glacier", "metfrag"):
        df["has_" + f] = df.groupby("mid")[f].transform(lambda v: v.notna().any())

    mols = []
    for mid, g in df.groupby("mid", sort=False):
        if not (int(g.truth.sum()) >= 1):
            continue
        g = g.sort_values("pop", ascending=False, kind="stable")
        n = min(a.topn, len(g))
        smis = list(g.smiles)[:n]
        fms = []
        for s in smis:
            m = Chem.MolFromSmiles(s)
            fms.append(rdMolDescriptors.CalcMolFormula(m) if m is not None else "<bad:%s>" % s)
        mols.append(dict(
            mid=mid, smis=smis, fms=fms, truth=int(g.truth.values.argmax()),
            gd={s: (float(v) if pd.notna(v) else None) for s, v in zip(g.smiles, g.glacier)},
            mf={s: (float(v) if pd.notna(v) else None) for s, v in zip(g.smiles, g.metfrag)},
            n_all=len(g)))
    print(f"molecules with a truth and a pop score: {len(mols)}  (cands/molecule median "
          f"{pd.Series([m['n_all'] for m in mols]).median():.0f})")

    # ---------------- group statistics ----------------
    st = dict(mol=len(mols), with_group=0, g2=0, g3p=0, mol_g2_only=0, mol_g3p=0)
    two_flip = 0          # 2-groups where both re-scorers prefer the lower-ranked member
    two_flip_truth2 = 0   # ... and the truth sits at rank 2 of that pair
    rank2_truth = 0
    rank2_same_formula_pair = 0
    for m in mols:
        groups = {}
        for i, f in enumerate(m["fms"]):
            groups.setdefault(f, []).append(i)
        multi = [idx for idx in groups.values() if len(idx) >= 2]
        if multi:
            st["with_group"] += 1
        g2 = [idx for idx in multi if len(idx) == 2]
        g3 = [idx for idx in multi if len(idx) >= 3]
        st["g2"] += len(g2)
        st["g3p"] += len(g3)
        st["mol_g2_only"] += int(bool(g2) and not g3)
        st["mol_g3p"] += int(bool(g3))
        if m["truth"] == 1:
            rank2_truth += 1
            pair = next((idx for idx in g2 if idx == [0, 1]), None)
            if pair:
                rank2_same_formula_pair += 1
        for idx in g2:
            vals = []
            for d in (m["gd"], m["mf"]):
                a0, a1 = d[m["smis"][idx[0]]], d[m["smis"][idx[1]]]
                vals.append(None if a0 is None or a1 is None else (a1 > a0))
            if vals[0] is True and vals[1] is True:
                two_flip += 1
                if idx == [0, 1] and m["truth"] == 1:
                    two_flip_truth2 += 1
    print("group stats:", json.dumps(st))
    print(f"2-member groups where BOTH re-scorers prefer the lower-ranked member: {two_flip}")
    print(f"molecules whose truth is at rank 2: {rank2_truth}; of which the rank1/rank2 pair is a "
          f"2-member same-formula group: {rank2_same_formula_pair}")
    print(f"  of those, both re-scorers prefer the truth (the case the 0.5/0.5 tie rule forbids): {two_flip_truth2}")

    # ---------------- variants ----------------
    base = lambda n: [1.0 / (i + 1) for i in range(n)]
    V = {
        "kz  top25 lam.5/.5  minc2 full": dict(d=("gd", "mf"), lam=(0.5, 0.5), topn=None, minc=2, lock=False),
        "A   top25 lam.65/.65 minc2 full": dict(d=("gd", "mf"), lam=(0.65, 0.65), topn=None, minc=2, lock=False),
        "A'  top25 lam.6/.6   minc2 full": dict(d=("gd", "mf"), lam=(0.6, 0.6), topn=None, minc=2, lock=False),
        "B   top25 lam.5/.5   minc3 full": dict(d=("gd", "mf"), lam=(0.5, 0.5), topn=None, minc=3, lock=False),
        "C   top25 lam.5/.5   minc2 lock1": dict(d=("gd", "mf"), lam=(0.5, 0.5), topn=None, minc=2, lock=True),
        "D   top25 lam.35/.65 minc2 full": dict(d=("gd", "mf"), lam=(0.35, 0.65), topn=None, minc=2, lock=False),
        "E   top25 lam1.0/.5  minc2 full": dict(d=("gd", "mf"), lam=(1.0, 0.5), topn=None, minc=2, lock=False),
        "F   gl only (0.5)    minc2 full": dict(d=("gd",), lam=(0.5,), topn=None, minc=2, lock=False),
        "G   mf only (0.5)    minc2 full": dict(d=("mf",), lam=(0.5,), topn=None, minc=2, lock=False),
    }
    out = []
    for name, cfg in V.items():
        tot = 0.0
        n1 = 0
        for m in mols:
            n = len(m["smis"])
            order = list(range(n))
            sc = [m[k] for k in cfg["d"]]
            if cfg["lock"]:
                o = gl_fuse.rerank_multi(m["smis"][1:], None, base(n)[1:], m["fms"][1:], sc,
                                         list(cfg["lam"]), top_n=n - 1, min_covered=cfg["minc"])
                order = [0] + [1 + i for i in o]
            else:
                order = gl_fuse.rerank_multi(m["smis"], None, base(n), m["fms"], sc,
                                             list(cfg["lam"]), top_n=n, min_covered=cfg["minc"])
            rr = rr_at(order, m["truth"], n)
            tot += rr
            n1 += int(order and order[0] == m["truth"])
        mrr = tot / len(mols)
        out.append((name, mrr, n1))
        print(f"  {name:36s} MRR@25 = {mrr:.4f}   rank1 = {n1}")

    kz = out[0][1]
    print(f"\nbaseline (kz rule) MRR@25 = {kz:.4f}, rank1 = {out[0][2]}/{len(mols)}")
    for name, mrr, n1 in out[1:]:
        print(f"  {name:36s} dMRR = {mrr - kz:+.4f}  drank1 = {n1 - out[0][2]:+d}")

    if a.out:
        Path(a.out).write_text(json.dumps(dict(stats=st, two_flip=two_flip, rank2_truth=rank2_truth,
                                              rank2_same_formula_pair=rank2_same_formula_pair,
                                              two_flip_truth2=two_flip_truth2,
                                              variants=[dict(name=n, mrr=m, rank1=r) for n, m, r in out],
                                              n_mols=len(mols)), indent=1), encoding="utf-8")
        print("wrote", a.out)


if __name__ == "__main__":
    main()
