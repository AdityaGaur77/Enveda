"""T13_SUBF bench: 116 r5-clean lists, wcap-faithful base order, MS2 subformula coverage per top candidate.

Base order = the established r5 proxy (4-V-model z sum .48/.22/.16/.14 + .25 z(pop)), top 25
(n1_leakfree / t12t_bench). Coverage = frag_rescore default cfg (untrained MetFrag-lite: share of
observed intensity explained by the candidate's 0/1/2-bond fragments), per query's own spectra.
Nothing reads the truth.

Writes analysis/deepseek/work/t13s_bench.pkl
"""
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "analysis/deepseek/work"
sys.path.insert(0, str(ROOT / "analysis/formula_eval"))
sys.path.insert(0, str(ROOT / "analysis/deepseek"))

import frag_rescore as frag  # noqa: E402
import n1_leakfree as N  # noqa: E402

TOP = 10          # candidates scored per list (ranks 1-10)
MAX_PEAKS = 120   # parallax_physical.select_spectra keeps the 120 most intense per spectrum
MAX_SPECTRA = 12


def half(qk):
    return int(hashlib.md5(qk.encode()).hexdigest(), 16) % 2


def spectra_of(g):
    """same subset parallax uses: per adduct the two spectra with most peaks, at most 12, 120 peaks each."""
    rows = []
    for r in g.itertuples(index=False):
        mz = np.asarray(r.mzs, float).ravel()
        it = np.asarray(r.its, float).ravel()
        k = min(len(mz), len(it))
        mz, it = mz[:k], it[:k]
        ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
        mz, it = mz[ok], it[ok]
        if len(mz) < 5:
            continue
        order = np.argsort(it)[-MAX_PEAKS:]
        rows.append(dict(adduct=str(r.adduct), prec=float(r.precursor_mz),
                         mode=1 if str(r.pol).lower().startswith("pos") else -1,
                         mz=mz[order], it=it[order], npk=int(ok.sum())))
    by = {}
    for x in rows:
        by.setdefault(x["adduct"], []).append(x)
    out = []
    for a in sorted(by):
        out += sorted(by[a], key=lambda x: -x["npk"])[:2]
    return out[:MAX_SPECTRA]


def load():
    c41 = N.load_c41()          # p531r2b cell 41: _c2_z / _c2_chem (byte-identical in p531wcap)
    clean_df = pd.read_parquet(W / "r5_clean150.parquet")
    clean = set(clean_df.key.astype(str))
    hold = set((ROOT / "research/r1213/ft/hold_keys.txt").read_text().split())
    assert clean <= hold
    truth = dict(zip(clean_df.key.astype(str), clean_df.truth_skey.astype(str)))
    rows = {str(r["qk"]): r for r in pd.read_pickle(W / "r5_scores_300.pkl")["rows"] if str(r["qk"]) in clean}
    rows.update({str(r["qk"]): r for r in pd.read_pickle(W / "r5_scores_1000.pkl")["rows"] if str(r["qk"]) in clean})
    pop_df = pd.read_parquet(W / "r5_pool_cands2_all.parquet", columns=["qk", "skey", "pop"])
    pop_df = pop_df[pop_df.qk.astype(str).isin(clean)]
    pop = {(str(a), str(b)): float(c) for a, b, c in zip(pop_df.qk, pop_df.skey, pop_df["pop"])}
    sp = pd.read_parquet(W / "r5_spectra.parquet")
    sp = sp[sp.key.astype(str).isin(clean)].copy()
    sp["key"] = sp.key.astype(str)
    spectra = {qk: g.copy() for qk, g in sp.groupby("key")}
    formula, metric_key = c41["_c2_chem"]()
    out = []
    for qk in sorted(rows):
        r = rows[qk]
        if len(r["keys"]) < 2 or qk not in spectra:
            continue
        assert all(np.isfinite(np.asarray(r[m], float)).all() for m in N.MODELS), qk
        nn = sum(N.LAM[m] * N.z(r[m]) for m in N.MODELS)
        pv = np.array([pop.get((qk, str(k)), np.nan) for k in r["keys"]], float)
        pv = np.where(np.isfinite(pv), pv, np.nanmin(pv) if np.isfinite(pv).any() else 0.0)
        base = nn + 0.25 * N.z(pv)
        order = np.argsort(-base, kind="stable")[:25]
        keys = [str(r["keys"][i]) for i in order]
        if len(set(keys)) != len(keys):
            seen, keep = set(), []
            for i in order:
                k = str(r["keys"][i])
                if k in seen:
                    continue
                seen.add(k)
                keep.append(i)
            order = np.array(keep)
            keys = [str(r["keys"][i]) for i in order]
        S = [str(r["smiles"][i]) for i in order]
        g = spectra[qk]
        pol = set(g.pol.astype(str).str.lower())
        out.append(dict(
            qk=qk, h=half(qk), keys=keys, S=S,
            raw={m: {str(r["smiles"][i]): float(np.asarray(r[m], float)[i]) for i in order} for m in N.MODELS},
            pooolz={m: np.array([float(np.asarray(N.z(r[m]), float)[i]) for i in order]) for m in N.MODELS},
            base=np.array([float(base[i]) for i in order]),
            pop={str(r["keys"][i]): float(pv[i]) for i in order},
            t=(keys.index(truth[qk]) + 1) if truth[qk] in keys else 0,
            weak=bool(pol <= {"positive", "pos", "+"}),
            has_mh=bool(g.adduct.astype(str).eq("[M+H]+").any()),
            formula=[formula(s) for s in S],
            metric=[metric_key(s) for s in S],
        ))
    assert len(out) == 116, len(out)
    return out, spectra, c41


def coverage(Q, spectra):
    frag.warmup()
    cache = {}
    t0 = time.time()
    cov = {}
    for i, d in enumerate(Q):
        spec = spectra_of(spectra[d["qk"]])
        smis = d["S"][:TOP]
        v = frag.score_molecule(spec, smis, cfg=None, cache=cache)
        v = [float("nan") if x is None else float(x) for x in v]
        cov[d["qk"]] = dict(S=smis, cov=v, n_spec=len(spec))
        if (i + 1) % 20 == 0:
            print(f"{i+1}/{len(Q)} {round(time.time()-t0,1)}s cache={len(cache)}", flush=True)
    return cov


def main():
    t0 = time.time()
    Q, spectra, c41 = load()
    print("loaded", len(Q), "lists", round(time.time() - t0, 1), "s", flush=True)
    cov = coverage(Q, spectra)
    with open(W / "t13s_bench.pkl", "wb") as f:
        pickle.dump(dict(Q=Q, cov=cov, TOP=TOP), f)
    c = np.concatenate([np.asarray([v for v in x["cov"] if np.isfinite(v)]) for x in cov.values()])
    print("lists", len(Q), "cov cells", c.size, "q", np.round(np.quantile(c, [0, .1, .5, .9, 1]), 3))
    print("seconds", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
