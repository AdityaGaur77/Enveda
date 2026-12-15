"""Canonical-key rebuild of a candidate pool table (generic version of r5_rebuild.py).

Usage: python analysis/deepseek/r5_rebuild2.py --cand r5_pool_cands_extra.parquet \
        --q r5_extra_queries.parquet --tag extra
"""
import argparse
import numpy as np
import pandas as pd

WORK = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", default="r5_pool_cands.parquet")
    ap.add_argument("--q", default="r5_queries.parquet")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    cand = pd.read_parquet(WORK + "/" + a.cand)
    km = pd.read_parquet(WORK + "/r5_scorekeys.parquet")
    q = pd.read_parquet(WORK + "/" + a.q)
    smap = {s: (k if k else "") for s, k in zip(km.smiles.astype(str), km.skey.astype(str))}

    extra = sorted((set(cand.smiles.astype(str)) | set(q.smiles.astype(str))) - set(smap))
    if extra:
        from rdkit import Chem, RDLogger
        from rdkit.Chem.MolStandardize import rdMolStandardize
        RDLogger.DisableLog("rdApp.*")
        te = rdMolStandardize.TautomerEnumerator()
        for s in extra:
            m = Chem.MolFromSmiles(s)
            if m is None:
                smap[s] = ""
                continue
            try:
                smap[s] = Chem.MolToInchiKey(te.Canonicalize(m))[:14]
            except Exception:
                smap[s] = Chem.MolToInchiKey(m)[:14]

    cand["skey"] = [smap.get(s, "") or r for s, r in zip(cand.smiles.astype(str), cand.ck.astype(str))]
    q["truth_skey"] = [smap.get(s, "") or k for s, k in zip(q.smiles.astype(str), q.key.astype(str))]
    prio = {"pubchem": 0, "pool": 1, "coconut": 2}
    cand["pr"] = cand.src.map(prio).fillna(3).astype(int)
    cand = cand.sort_values(["qk", "skey", "pr", "pop"], ascending=[True, True, True, False])
    ded = cand.drop_duplicates(["qk", "skey"], keep="first")
    ded = ded[ded.skey.astype(str).str.len() == 14]

    rows = []
    for r in q.itertuples(index=False):
        sub = ded[ded.qk == str(r.key)]
        rows.append(dict(key=r.key, truth_skey=r.truth_skey, formula=r.formula,
                         exact_mass=float(r.exact_mass), adduct=r.adduct,
                         instrument=r.instrument, n_spec=int(r.n_spec), pool=int(len(sub)),
                         truth_in=bool((sub.skey == str(r.truth_skey)).any())))
    q2 = pd.DataFrame(rows)
    q2.to_parquet(WORK + ("/r5_queries2%s.parquet" % a.tag))
    ded[["qk", "skey", "smiles", "src", "pop", "ck"]].rename(columns={"ck": "raw"}).to_parquet(
        WORK + ("/r5_pool_cands2%s.parquet" % a.tag))
    print("queries", len(q2), "pool median", q2.pool.median(), "truth in pool", int(q2.truth_in.sum()))


if __name__ == "__main__":
    main()
