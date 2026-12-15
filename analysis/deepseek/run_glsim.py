"""RUN C: does GLACIER forward simulation rank the class-3 truth to the top of the VT window?

For panel dbdrop molecules whose truth is VT-generated but ranked deep in the fz-only channel,
simulate GLACIER spectra ([M+H]+ / [M+Na]+ x CE 20/40/60, positive mode only) for the truth and the
top-N fz rivals, then compare binned cosine of the query spectrum against each. Reports the truth's
rank under cosine alone and fused with the channel score.

python analysis/deepseek/run_glsim.py [--mols N] [--rivals 10]
Output: analysis/deepseek/out_class3/glsim_rank.json
"""
import argparse
import json
import os
import sys
import time
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = r"C:/Users/adity/Downloads/Enveda"
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "ext", "ahmedberatozer__casmi26-glacier"))

T0 = time.time()


def log(*a):
    print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)


def binned(mz, it, lo=30.0, hi=1100.0, step=0.02):
    n = int((hi - lo) / step)
    v = np.zeros(n, np.float32)
    idx = ((np.asarray(mz) - lo) / step).astype(int)
    ok = (idx >= 0) & (idx < n)
    np.maximum.at(v, idx[ok], np.asarray(it, np.float32)[ok])
    return v


def cosine(a, b):
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 0 else 0.0


def zs(x):
    x = np.asarray(x, np.float64)
    ok = np.isfinite(x)
    out = np.full(len(x), -5.0)
    if ok.sum() > 1:
        out[ok] = (x[ok] - x[ok].mean()) / (x[ok].std() or 1.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mols", type=int, default=12)
    ap.add_argument("--rivals", type=int, default=10)
    ap.add_argument("--ces", default="20,40,60")
    ap.add_argument("--hours", type=float, default=0, help="stop starting new molecules after this many hours")
    a = ap.parse_args()
    ces = [float(x) for x in a.ces.split(",")]

    import vt_lib as L
    bench = {m["mid"].split(":")[-1]: m for m in L.load_bench()}
    import pandas as pd
    pop = pd.read_csv(os.path.join(HERE, "out_class3", "panel_hidden_population.csv"))
    pop = pop[(pop.in_window) & (pop.npar_vt > 0)]
    pop["in_bench"] = pop.molecule.isin(set(bench))
    pop = pop[pop.in_bench]
    # positive-mode adducts only (GLACIER is positive); order by npar desc
    picks = list(pop.sort_values("npar_vt", ascending=False).molecule)[: a.mols * 2]
    outp = os.path.join(HERE, "out_class3", "glsim_rank.json")
    out = json.load(open(outp, encoding="utf-8")) if os.path.exists(outp) else []
    done = {o["molecule"] for o in out}
    picks = [m for m in picks if m not in done]
    log(f"population {len(pop)}, done {len(done)}, testing up to {a.mols} positive-mode molecules")

    import pandas as pd
    import pyarrow.parquet as pq
    cols = ["ingest_lib", "inchikey14", "ionization_mode", "adduct", "precursor_mz",
            "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"]
    pf = pq.ParquetFile(os.path.join(ROOT, "data", "train.parquet"))
    parts = []
    for rg in range(pf.metadata.num_row_groups):
        t = pq.read_row_group if False else pf.read_row_group(rg, columns=cols).to_pandas()
        parts.append(t[t.ingest_lib == "enveda-np-examples"])
    q = pd.concat(parts, ignore_index=True)
    log(f"panel spectra rows {len(q)}")

    import torch
    import gl_runner as GR
    GR.setup_env(types.SimpleNamespace(
        pkg=os.path.join(ROOT, "ext", "ahmedberatozer__casmi26-glacier"), site="none",
        wheels=None, any_rdkit=True), log)
    import ms_pred.common.chem_utils as cu
    cu.user_cache_dir = lambda name, *x, **k: os.path.join(__import__("tempfile").gettempdir(),
                                                           "ice_ms_pred_cache", name)
    from ms_pred.glacier import joint_model as GJM
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt
    RDLogger.DisableLog("rdApp.*")

    PKG = os.path.join(ROOT, "ext", "ahmedberatozer__casmi26-glacier")
    c = torch.load(os.path.join(PKG, "ckpt", "glacier.pt"), map_location="cpu", weights_only=True)
    hp = {k: v for k, v in dict(c["hyper_parameters"]).items() if not str(k).startswith("_")}
    GR._align_onehot_tables(c["state_dict"])
    model = GJM.JointModel(**hp)
    model.load_state_dict(c["state_dict"], strict=True)
    model._predict_prepared = True
    model = model.eval().to("cpu")
    P = GR.Predictor(model, "cpu", 32, log)
    log("GLACIER loaded")

    ADD = {"[M+H]+": 1.007276, "[M+Na]+": 22.989218}
    import run_channel as RC
    bank, bits = RC.load_bank()
    pm = L.load_pool()
    POOL = L.build_canon_sets(pm)
    pool_keys = set(pm.key.values)
    wg = RC.WindowGen(pm)
    from casmi import chem as C
    out = []
    for r in picks:
        if a.hours and time.time() - T0 > 3600 * a.hours:
            log(f"time budget {a.hours} h reached: stopping")
            break
        mol = r
        mrec = bench.get(mol)
        if mrec is None:
            continue
        truth = mrec["truth_smiles"]
        sk_t = L.score_key(truth)
        sub = q[q.inchikey14 == mol]
        if not len(sub):
            continue
        # dominant positive adduct
        pos = sub[sub.adduct.isin(ADD)]
        if not len(pos):
            continue
        ad = pos.adduct.value_counts().index[0]
        # query spectrum: best-intensity positive row
        row = pos.loc[pos.ms2_normalized_intensities.map(lambda v: float(np.max(v))).idxmax()]
        qv = binned(row.ms2_mzs, row.ms2_normalized_intensities)
        spectra = RC.spectra_from_rows(sub)
        tgt = RC.target_of(spectra)
        z = RC.vc.molecule_logits(bank, spectra)
        rows = wg.gen(tgt)
        kept, stats, s_all, keys = RC.channel(rows, z, bits, pool_keys - {sk_t})
        ch_rank = next((j + 1 for j, c2 in enumerate(kept) if c2["key"] == sk_t), None)
        rivals = [c2["smi"] for c2 in kept[:a.rivals + 5] if c2["key"] != sk_t][:a.rivals]
        structs = [s for s in [truth] + rivals if GR.smiles_ok(s)[0]]  # populates GR._CANON
        log(f"{mol}: truth channel rank {ch_rank}, simulating {len(structs)} structures")
        jobs = {(s, ad, "QTOF", ce) for s in structs for ce in ces}
        with torch.no_grad():
            P.predict(jobs, float("inf"))
        log(f"  predict done: ok {P.n_pred - P.n_fail}/{P.n_pred} (last_err {P.last_err[:80]!r})")
        cos = {}
        for s in structs:
            best = -1.0
            for ce in ces:
                pr = P.cache.get((s, ad, "QTOF", ce))
                if pr is None or len(pr[0]) < 3:
                    continue
                sv = binned(pr[0], pr[1])
                best = max(best, cosine(qv, sv))
            cos[s] = best
        if all(v <= -1.0 for v in cos.values()):
            log(f"  WARNING: no GLACIER predictions usable for {mol}")
        P.cache.clear()
        P.pcache.clear()
        wg.clear()
        # candidates: truth + top-15 channel rows; ranks by cosine and by fused score
        svals = {c2["key"]: c2["s"] for c2 in kept[:15]}
        cand_keys = list(dict.fromkeys([sk_t] + [c2["key"] for c2 in kept[:15]]))
        cos_of = {}
        for s in [truth] + [c2["smi"] for c2 in kept[:15]]:
            kk = L.score_key(s)
            if kk is not None:
                cos_of.setdefault(kk, cos.get(s, -1.0))
        zc = zs([cos_of.get(kk, -1.0) for kk in cand_keys])
        fused_of = {kk: (svals.get(kk, -5.0) + 0.5 * zz) for kk, zz in zip(cand_keys, zc)}
        ct = cos_of.get(sk_t, -1.0)
        ft = fused_of.get(sk_t, -99.0)
        cos_rank = 1 + sum(1 for kk in cand_keys if kk != sk_t and cos_of.get(kk, -1.0) > ct)
        fused_rank = 1 + sum(1 for kk in cand_keys if kk != sk_t and fused_of[kk] > ft)
        out.append(dict(molecule=mol, truth=truth, adduct=ad, cos=round(ct, 3),
                        cos_rank=cos_rank, fused_rank=fused_rank, channel_rank=ch_rank,
                        top_rivals=sorted(((round(cos_of[kk], 3), kk) for kk in cand_keys
                                           if kk != sk_t), reverse=True)[:3]))
        log(f"{mol}: cos {ct:.3f} cos_rank {cos_rank} fused_rank {fused_rank} "
            f"channel_rank {ch_rank}")
        json.dump(out, open(outp, "w"), indent=1)
        if len([o for o in out]) >= a.mols + len(done):
            break
    json.dump(out, open(outp, "w"), indent=1)
    if out:
        cr = [o["cos_rank"] for o in out]
        fr = [o["fused_rank"] for o in out]
        log(f"SUMMARY mols={len(out)} cos_rank<=3 {sum(x <= 3 for x in cr)}/{len(cr)} "
            f"median {np.median(cr)} | fused_rank<=3 {sum(x <= 3 for x in fr)}/{len(fr)} "
            f"median {np.median(fr)} | channel median {np.median([o['channel_rank'] or 99 for o in out])}")


if __name__ == "__main__":
    main()
