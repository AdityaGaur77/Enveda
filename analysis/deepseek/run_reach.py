"""RUN A: VT reach audit — is each class-3 bench truth a derivative of a pool structure?

Exact structure-space test, model-free (leak-free). Method: for every truth, apply the INVERSE of
every VT transform (the casmi.derive.py table = the table VT0 was built with, + gen_reach2 extras)
to the truth; the inverse products are the only possible one-step parents. Membership of a parent in
the candidate pool (canon no-stereo smiles set of the 710,701 pool structures) == the truth is a row
of the VT0 tier. Hits are forward-validated. Two-step arms capped (approximate).

Outputs: analysis/deepseek/out_class3/reach_audit.csv, reach_twostep.csv, reach_summary.json
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vt_lib as L  # noqa: E402

from rdkit import Chem  # noqa: E402

T0 = time.time()
TBL = L.table()                       # (name, fwd, delta, inv)
VT_NAMES = [t[0] for t in TBL[:46]]   # first 46 = the casmi.derive table (VT0)
INV = {t[0]: t[3] for t in TBL}
FWD = {t[0]: t[1] for t in TBL}

POOL = None
PM = None


def reach_one(truth_smi, use_extra=False, max_products=64):
    """One-step inverse reach. Returns dict with npar, tfmask, e1 parents, validation."""
    m = Chem.MolFromSmiles(truth_smi)
    if m is None:
        return dict(npar=0, tfmask=[], e1=[], n_e1=0, val=(0, 0))
    names = list(VT_NAMES) + ([t[0] for t in TBL[46:]] if use_extra else [])
    e1, tfmask, val_n, val_ok = {}, [], 0, 0
    for name in names:
        prods = L.run_one(m, INV[name], max_products=max_products)
        for p in prods:
            e1.setdefault(p, []).append(name)
        hits = [p for p in prods if p in POOL]
        if hits:
            tfmask.append(name)
            for p in hits:  # forward-validate
                val_n += 1
                pk = Chem.MolFromSmiles(p)
                fwd = L.run_one(pk, FWD[name], max_products=300) if pk is not None else []
                tc = L.canon_smiles(truth_smi)
                if any(L.canon_smiles(x) == tc for x in fwd):
                    val_ok += 1
    npar_keys = set()
    for p in e1:
        if p in POOL:
            npar_keys.update(POOL[p])
    return dict(npar=len(npar_keys), tfmask=tfmask, e1=list(e1), n_e1=len(e1), val=(val_n, val_ok))


def two_step_worker(args):
    """Apply every inverse transform to a chunk of E1 parents; return all E2 products."""
    truth_smi, parents, cap_per_pt = args
    m = Chem.MolFromSmiles(truth_smi)
    out = set()
    if m is None:
        return []
    for p in parents:
        pm_ = Chem.MolFromSmiles(p)
        if pm_ is None:
            continue
        for name in VT_NAMES:
            for q in L.run_one(pm_, INV[name], max_products=cap_per_pt):
                out.add(q)
                if len(out) >= 80000:
                    return sorted(out)
    return sorted(out)


def main():
    global POOL, PM
    import multiprocessing as mp

    print("building pool canon sets ...", flush=True)
    PM = L.load_pool()
    POOL = L.build_canon_sets(PM)
    print(f"pool canon keys {len(POOL)} ({time.time()-T0:.0f}s)", flush=True)
    pool_keys = set(PM.key.values)

    bench = L.load_bench()
    rows = []
    for molrec in bench:
        truth = molrec["truth_smiles"]
        sk = L.score_key(truth)
        rows.append(dict(mid=molrec["mid"], lib=molrec["lib"], truth=truth, sk=sk,
                         in_pool=sk in pool_keys))
    df = pd.DataFrame(rows)
    df["popnan"] = [not np.isfinite(next((c["pop"] for c in m["cands"] if c["truth"]), float("nan")))
                    for m in bench]
    print(f"bench {len(df)} | pop-NaN {df.popnan.sum()} | score_key in pool {df.in_pool.sum()}", flush=True)

    out = []
    for i, r in df.iterrows():
        t0 = time.time()
        a = reach_one(r.truth, use_extra=False)
        b = reach_one(r.truth, use_extra=True)
        rec = dict(mid=r.mid, lib=r.lib, in_pool=r.in_pool, sk=r.sk,
                   npar_vt=a["npar"], tfs="|".join(a["tfmask"]), n_e1=a["n_e1"],
                   val_n=a["val"][0], val_ok=a["val"][1],
                   npar_vt_new=b["npar"], tfs_new="|".join(b["tfmask"]), n_e1_new=b["n_e1"],
                   secs=round(time.time() - t0, 1))
        out.append(rec)
        print(f"[{i+1}/{len(df)}] {r.mid} in_pool={r.in_pool} npar={a['npar']} "
              f"npar_new={b['npar']} ({rec['secs']}s)", flush=True)
    df1 = pd.DataFrame(out)
    df1.to_csv(os.path.join(L.OUT, "reach_audit.csv"), index=False)

    # ---- two-step for the VT-missed molecules (npar_vt_new == 0), capped, approximate

    def popnan_flags():
        b = L.load_bench()
        return {m["mid"] for m in b
                if not np.isfinite(next((c["pop"] for c in m["cands"] if c["truth"]), float("nan")))}
    missed = df1[((df1.npar_vt_new == 0) & (df1.mid.isin(popnan_flags()))) |
                 ((df1.npar_vt_new == 0) & (df1.lib == "enveda-np-examples"))]
    print(f"VT-missed molecules for two-step: {len(missed)}", flush=True)
    truth_of = {m["mid"]: m["truth_smiles"] for m in bench}
    two = []
    for _, r in missed.iterrows():
        a = reach_one(truth_of[r.mid], use_extra=True)
        parents = [p for p in a["e1"] if p not in POOL][:300]
        if not parents:
            two.append(dict(mid=r.mid, two_hit=0, n_e2=0))
            continue
        with mp.Pool(min(8, os.cpu_count() or 4)) as p:
            chunks = [parents[k::8] for k in range(8)]
            res = p.map(two_step_worker, [(r.truth, ch, 8) for ch in chunks])
        e2 = set().union(*[set(x) for x in res]) if res else set()
        hits = {q: POOL[q] for q in e2 if q in POOL}
        two.append(dict(mid=r.mid, two_hit=len(hits), n_e2=len(e2)))
        print(f"two-step {r.mid}: E2 {len(e2)}, pool hits {len(hits)}", flush=True)
    pd.DataFrame(two).to_csv(os.path.join(L.OUT, "reach_twostep.csv"), index=False)

    # ---- summary
    b = L.load_bench()
    popnan = {m["mid"] for m in b
              if not np.isfinite(next((c["pop"] for c in m["cands"] if c["truth"]), float("nan")))}
    df1["popnan"] = df1.mid.isin(popnan)
    summ = {}
    for arm, col in [("vt_one_step", "npar_vt"), ("vt_plus_new_rules", "npar_vt_new")]:
        for pop, sel in [("popnan88", df1.popnan), ("enveda", df1.lib == "enveda-np-examples"),
                         ("all", df1.popnan | (df1.lib == "enveda-np-examples"))]:
            d = df1[sel]
            summ[f"{arm}_{pop}"] = round(float((d[col] > 0).mean()), 4)
        dconf = df1[sel & (df1.val_ok > 0)]
        summ[f"{arm}_confirmed_{pop}"] = round(float((dconf[col] > 0).mean()), 4)
    t2 = pd.read_csv(os.path.join(L.OUT, "reach_twostep.csv"))
    summ["vt_two_step_on_missed"] = dict(n=len(t2), hits=int((t2.two_hit > 0).sum())) if len(t2) else None
    vr = df1[df1.val_n > 0]
    summ["forward_validation_rate"] = round(float(vr.val_ok.sum() / max(vr.val_n.sum(), 1)), 4)
    summ["n_forward_checks"] = int(vr.val_n.sum())
    summ["npar_median_reached_enveda"] = float(df1[(df1.lib == "enveda-np-examples") & (df1.npar_vt > 0)].npar_vt.median())
    json.dump(summ, open(os.path.join(L.OUT, "reach_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1), flush=True)
    print(f"done {time.time()-T0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
