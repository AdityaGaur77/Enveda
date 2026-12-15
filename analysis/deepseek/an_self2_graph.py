"""AN-SELF2 step 1: the test-to-test modified-cosine graph on the 307 SIM queries.

Same graph rule as an_self_pairs.py (notebook build_spectra / modified_cosine, same adduct,
>= 6 matched peaks, best cosine over shared adducts) but over the v66-SIM bench used by
an_hedge.md. Also emits, per query, the base (final-25) rank-1 structure and truth id, and
the md5-parity split used by an_hedge.

Run: py -3.14 -X utf8 analysis/deepseek/an_self2_graph.py
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
sys.path.insert(0, str(ROOT / "analysis" / "deepseek"))
from an_slots_build import notebook_nnet  # noqa: E402

W = ROOT / "analysis/deepseek/work"
OUT = W / "an_self2"
OUT.mkdir(exist_ok=True)


def main():
    t0 = time.time()
    d = json.loads((W / "an_hedge_b_warm.json").read_text(encoding="utf-8"))
    keys = sorted({str(r["key"]) for r in d["rows"] if r.get("status") == "ok"})
    print("bench keys", len(keys), flush=True)

    sp = pd.concat([pd.read_parquet(ROOT / f"work/msgpt/sim{k}_test.parquet") for k in range(3)],
                   ignore_index=True)
    sp["molecule_id"] = sp.molecule_id.astype(str)
    allowed = set(keys) & set(sp.molecule_id)
    print("keys with spectra", len(allowed), flush=True)

    ns = notebook_nnet()
    ns["_NNET_MIN_FREE_GB"] = 0.05
    spectra = ns["build_spectra"](sp[["molecule_id", "adduct", "precursor_mz", "ms2_mzs",
                                      "ms2_normalized_intensities"]], allowed)
    ids = sorted(spectra)
    print("query spectra", len(ids), "adducts",
          pd.Series([a for m in spectra.values() for a in m]).value_counts().to_dict(), flush=True)

    rows = []
    for i, l in enumerate(ids):
        for r in ids[i + 1:]:
            best = None
            for add in sorted(set(spectra[l]) & set(spectra[r])):
                c, n = ns["modified_cosine"](spectra[l][add], spectra[r][add])
                if n >= 6 and (best is None or c > best):
                    best = c
            if best is not None:
                rows.append(dict(a=l, b=r, cos=float(best)))
        if (i + 1) % 50 == 0:
            print("  ...", i + 1, "/", len(ids), round(time.time() - t0, 1), "s", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / "pairs.parquet", index=False)
    print("pairs", len(df), "edges>=0.5", int((df.cos >= 0.5).sum()),
          ">=0.6", int((df.cos >= 0.6).sum()), ">=0.7", int((df.cos >= 0.7).sum()),
          "max", round(float(df.cos.max()), 4) if len(df) else None, flush=True)

    # per-query base rank-1 / truth / split
    rk = pd.concat([pd.read_parquet(ROOT / f"work/out_v66-sim{k}/rank_rows.parquet")
                    for k in range(3)], ignore_index=True)
    st = pd.concat([pd.read_csv(ROOT / f"work/out_v66-sim{k}/sim_truth.csv") for k in range(3)])
    st["mid"] = st.mid.astype(str)
    truth_smi = st.drop_duplicates("mid").set_index("mid").smiles.to_dict()
    meta = []
    for k in ids:
        g = rk[rk.mid.astype(str) == k].sort_values("final_rank")
        g = g[(g.final_rank >= 1) & (g.final_rank <= 25)]
        base = [str(s) for s in g.smiles]
        fsc = [float(x) for x in g.fused_score]
        r1 = base[0] if base else None
        meta.append(dict(key=k, base_rank1=r1, n_base=len(base),
                         base_margin=(fsc[0] - fsc[1]) if len(fsc) > 1 else None,
                         base_top1_score=fsc[0] if fsc else None,
                         truth_smiles=truth_smi.get(k), base_smiles=base))
    pd.DataFrame(meta).to_parquet(OUT / "meta.parquet", index=False)
    print("meta saved", len(meta), "wall", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
