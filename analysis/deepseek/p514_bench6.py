"""NLC ALONE on the leak-free isomer bench (p514_bench5.py's bench), MSG-truth-free subset only.

Arms (MRR@25, rank-1, fixed/broken vs the kz arm):
  pop base            - the proxy candidate list as built (popularity order)
  kz [0.5, 0.5]       - gl_fuse.rerank_multi, cols [metfrag(ice stand-in), glacier] = kz's literal [ice, gl]
  NLC alone           - the Family-B NLC cell's exact arithmetic, NLC_RANK1=False (rank 1 NOT locked), W=1.0
  NLC -> kz           - NLC rewrites ranks 2-25, then the kz fusion on the NLC order (the Family-B pipeline order)
  NLC W=0.5 -> kz     - sensitivity on the weight

Run: py -3.14 -X utf8 analysis/deepseek/p514_bench6.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
sys.path.insert(0, str(ROOT / "analysis" / "deepseek"))
sys.path.insert(0, str(ROOT / "ext" / "ahmedberatozer__casmi26-glacier"))
import gl_fuse  # noqa: E402
from p514_bench2 import build  # noqa: E402

# ---- the NLC cell's exact arithmetic (exp369 c24 == exp365 c30 minus one config line), rank 1 NOT locked
src = (ROOT / "analysis/deepseek/p514/work/casmi26-exp369-0514-nlcr1-gl065/c24.py").read_text(encoding="utf-8")
head = src[: src.index("def _nlc_apply")]
NS: dict = {}
exec(compile(head, "nlc_cell", "exec"), NS)
NS["NLC_RANK1"] = False

MSG_TSV = ROOT / "ext/massspecgym/MassSpecGym.tsv"
BENCH_JSON = ROOT / "work/isobench/bench.json"


def msg_keys():
    df = pd.read_csv(MSG_TSV, sep="\t", usecols=["inchikey"], low_memory=False)
    return set(df.inchikey.astype(str).str[:14]) - {"nan"}


def main():
    bench = {m["mid"]: m for m in json.loads(BENCH_JSON.read_text(encoding="utf-8"))}
    mk = msg_keys()
    mols = build(25)
    n_all = len(mols)
    mols = [m for m in mols if bench.get(m["mid"], {}).get("key") not in mk]
    print(f"bench molecules {n_all} -> MSG-truth-free {len(mols)} "
          f"(truth InChIKey-14 not in MassSpecGym, any fold)")
    # spectra per molecule (NLC inputs), one DataFrame per mid with the cell's expected columns
    spec_of = {}
    for m in mols:
        rows = [dict(adduct=s["adduct"], precursor_mz=s["prec"], ms2_mzs=s["mz"],
                     ms2_normalized_intensities=s["it"]) for s in bench[m["mid"]]["spectra"]]
        spec_of[m["mid"]] = pd.DataFrame(rows)

    def nlc_order(m, w):
        NS["NLC_W"] = w
        specs = NS["_nlc_spectra"](spec_of[m["mid"]])
        if not specs:
            return list(range(len(m["smis"]))), False
        score, strength = NS["nlc_scores"](specs, m["smis"])
        if score is None:
            return list(range(len(m["smis"]))), False
        L = list(m["smis"])
        M, _sw = NS["nlc_rerank"](L, score, strength, False)
        pos = {}
        for i, s in enumerate(L):
            pos.setdefault(s, []).append(i)
        order = []
        for s in M:                       # nlc_rerank preserves the multiset
            order.append(pos[s].pop(0))
        return order, order != list(range(len(L)))

    def mrr_of(orders):
        tot = n1 = up = dn = 0.0
        for m, o in zip(mols, orders):
            n = len(o)
            t = m["truth"]
            if t < n:
                tot += 1.0 / (o.index(t) + 1)
            n1 += int(o[0] == t)
            up += int(o[0] == t and t != 0)
            dn += int(o[0] != t and t == 0)
        return tot / len(mols), int(n1), int(up), int(dn)

    pop_orders = [list(range(len(m["smis"]))) for m in mols]
    kz_orders, nlc_orders, nlc05_orders = [], [], []
    fired = 0
    for m in mols:
        n = len(m["smis"])
        b = [1.0 / (i + 1) for i in range(n)]
        cols = [m["sc"]["metfrag"], m["sc"]["glacier"]]      # kz order: [ice, gl]
        kz_orders.append(gl_fuse.rerank_multi(m["smis"], None, b, m["fms"], cols, [0.5, 0.5],
                                              top_n=n, min_covered=2))
        o_n, ch = nlc_order(m, 1.0)
        nlc_orders.append(o_n)
        fired += int(ch)
        o_n5, _ = nlc_order(m, 0.5)
        nlc05_orders.append(o_n5)
    # NLC -> kz: the fusion re-ranks formula groups of the NLC-ordered list (the Family-B pipeline order)
    def fuse_on(m, order):
        n = len(order)
        smis2 = [m["smis"][i] for i in order]
        fms2 = [m["fms"][i] for i in order]
        b = [1.0 / (i + 1) for i in range(n)]
        cols = [m["sc"]["metfrag"], m["sc"]["glacier"]]   # kz order: [ice, gl]
        o2 = gl_fuse.rerank_multi(smis2, None, b, fms2, cols, [0.5, 0.5], top_n=n, min_covered=2)
        return [order[i] for i in o2]

    nlckz_orders = [fuse_on(m, o) for m, o in zip(mols, nlc_orders)]
    nlckz05_orders = [fuse_on(m, o) for m, o in zip(mols, nlc05_orders)]

    kz_mrr, kz_n1, kz_up, kz_dn = mrr_of(kz_orders)
    rows = [("pop base (no fusion, no NLC)", *mrr_of(pop_orders)),
            ("kz [0.5, 0.5] (no NLC)", kz_mrr, kz_n1, kz_up, kz_dn),
            ("NLC alone (W=1.0, rank1 free)", *mrr_of(nlc_orders)),
            ("NLC -> kz [0.5, 0.5]", *mrr_of(nlckz_orders)),
            ("NLC W=0.5 -> kz [0.5, 0.5]", *mrr_of(nlckz05_orders))]
    print(f"\nNLC fired (re-sorted ranks 2-25) on {fired}/{len(mols)} molecules")
    print(f"{'arm':34s} {'MRR@25':>8} {'rank1':>6}  fixed/broken rank-1")
    for name, mrr, n1, up, dn in rows:
        print(f"  {name:32s} {mrr:8.4f} {n1:>6}  (+{up}/-{dn})")
    print("\ndeltas vs kz [0.5, 0.5]:")
    for name, mrr, n1, up, dn in rows[2:]:
        print(f"  {name:32s} dMRR {mrr - kz_mrr:+.4f}  drank1 {n1 - kz_n1:+d}")
    json.dump(dict(n=len(mols), n_all=n_all, fired=fired,
                   arms=[dict(name=n, mrr=m, rank1=r, fixed=u, broken=d) for n, m, r, u, d in rows]),
              open(ROOT / "analysis/deepseek/out_class3/nlc_bench.json", "w"), indent=1)


if __name__ == "__main__":
    main()
