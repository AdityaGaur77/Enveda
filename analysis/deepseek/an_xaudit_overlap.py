"""AN-XAUDIT step 1: measure how many SIM-bench truths are inside engine-1's training universe.

Engine-1 (frozen_0465 cells 26/36/37/39):
  - FPNet bank      : fpnet_full1.pt (else v4b fpnet_0.pt) -> trained on train.parquet spectra
  - library         : build_spec_cache(train.parquet) + external refs linked to train structures
  - pool            : train_structs.parquet + COCONUT, with precomputed pool_fp.npy fingerprints
  - ranker          : ranker_v4b.pkl (LightGBM, per config header 'retrained on the v1-engine simulation sim1x')

Check per v66-sim{0,1,2} bench truth (the an_xmodel 348):
  in train_structs.inchikey14  (structure in the competition train data = pool member)
  spectra of that structure in train.parquet (sid rows) -> fpnet_full1 training rows
  src (np/e180/lib) cross-tab.
Also prints the bench v_rank MRR (engine-1's own list) as the an_xmodel report has it.
Run: py -3.14 -X utf8 analysis/deepseek/an_xaudit_overlap.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi

RDLogger.DisableLog("rdApp.*")
ROOT = Path(r"C:\Users\adity\Downloads\Enveda")


def ik14(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    s = inchi.MolToInchi(m)
    if not s:
        return None
    k = inchi.InchiToInchiKey(s)
    return k[:14] if k else None


def main():
    # 1. bench truths from the three sim shards
    tr = []
    for k in range(3):
        st = pd.read_csv(ROOT / f"work/out_v66-sim{k}/sim_truth.csv")
        st["shard"] = k
        tr.append(st)
    tr = pd.concat(tr, ignore_index=True)
    print("sim_truth rows", len(tr), "cols", list(tr.columns))
    print(tr.head(3).to_string())
    bench = tr.drop_duplicates("mid")
    print("unique mids", len(bench))
    print("src counts:", bench["src"].value_counts().to_dict() if "src" in bench.columns else "no src col")

    # 2. engine-1 training universe: train_structs (pool train structures, derived from train.parquet)
    ts = pd.read_parquet(ROOT / "work/cache/train_structs.parquet",
                         columns=["inchikey14", "smiles", "key", "sid"])
    print("train_structs", ts.shape, "unique ik14", ts.inchikey14.nunique())

    # 3. InChIKey-14 of every bench truth (prefer explicit ik column, else RDKit)
    if "ik" in bench.columns:
        bench = bench.assign(bik=bench["ik"].astype(str))
    elif "inchikey14" in bench.columns:
        bench = bench.assign(bik=bench["inchikey14"].astype(str))
    else:
        bench = bench.assign(bik=[ik14(s) for s in bench["smiles"]])
    n_bad = int(bench.bik.isna().sum())
    print("truths with no ik14:", n_bad)

    # 4. overlap with the train structure universe
    ikset = set(ts.inchikey14)
    bench["in_train_structs"] = bench.bik.isin(ikset)
    print("bench truths in train_structs:", int(bench.in_train_structs.sum()), "/", len(bench))
    print(pd.crosstab(bench.src, bench.in_train_structs))

    # 5. spectra presence in train.parquet meta (fpnet_full1's training rows)
    meta_p = ROOT / "work/cache/spec_meta.parquet"
    if meta_p.exists():
        sm = pd.read_parquet(meta_p, columns=["sid"])
        sids = set(sm.sid.unique())
        ts["has_spec"] = ts.sid.isin(sids)
        m = bench.merge(ts.drop_duplicates("inchikey14")[["inchikey14", "sid", "has_spec"]]
                        .rename(columns={"inchikey14": "bik"}), on="bik", how="left")
        print("bench truths with >=1 train.parquet spectrum row (fpnet training):",
              int((m.has_spec == True).sum()), "/", len(bench))
        print("bench truths matched to a sid:", int(m.sid.notna().sum()))

    # 6. engine-1's own list MRR on this bench (the 0.95 claim)
    ranks = {}
    for k in range(3):
        sr = pd.read_csv(ROOT / f"work/out_v66-sim{k}/sim_ranks.csv")
        sr["mid"] = sr.mid.astype(str)
        for r in sr.itertuples(index=False):
            ranks[r.mid] = int(r.rank)
    tr_rank = bench["mid"].map(ranks)
    mrr_e1 = 0.0  # placeholder; the v_rank MRR needs rank_rows (computed in an_xmodel_build)
    rk = pd.concat([pd.read_parquet(ROOT / f"work/out_v66-sim{k}/rank_rows.parquet",
                                    columns=["mid", "v_rank", "is_truth"]) for k in range(3)],
                   ignore_index=True)
    top1 = rk[(rk.v_rank == 1)].groupby("mid").is_truth.max()
    print("engine-1 v_rank top-1 on the 348 bench:",
          round(float(top1.mean()), 4), "n mids", len(top1))

    # 7. save the audit table
    out = ROOT / "analysis/deepseek/work/an_xaudit_overlap.json"
    rec = dict(n_bench=int(len(bench)),
               n_in_train_structs=int(bench.in_train_structs.sum()),
               src_counts={str(k): int(v) for k, v in bench.src.value_counts().items()},
               in_by_src={str(k): int(v) for k, v in
                          bench[bench.in_train_structs].src.value_counts().items()},
               e1_top1=round(float(top1.mean()), 4))
    out.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print("saved", out)
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
