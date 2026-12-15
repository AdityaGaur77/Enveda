"""T12_SUBF step 1: MS2 subformula-explanation coverage per (r5 list, candidate).

Coverage = the untrained MetFrag-lite score already vendored in analysis/formula_eval/frag_rescore.py:
share of observed MS2 intensity explained by a candidate's 0/1/2-bond-cleavage fragments
(default deployed config used by parallax_physical). Query spectra come from r5_spectra.parquet;
candidate structures from the r5 score packs. Nothing here reads the truth.

Output: analysis/deepseek/work/t12_subf_cov.pkl   {qk: {"smiles": [...], "cov": [...], "per_spectrum": n}}
"""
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
import n1_leakfree as n1  # noqa: E402

MAX_PEAKS = 120          # parallax_physical.select_spectra keeps the 120 most intense
MAX_SPECTRA = 12


def load_c41_w():
    p = next((ROOT / "kaggle/p531r2w").glob("*.ipynb"))
    nb = json.loads(p.read_text(encoding="utf8"))
    src = "".join(nb["cells"][41]["source"])
    g = {"__name__": "c2_test", "IS_RERUN": True, "NB_T0": time.time()}
    exec(src, g)
    return g


def query_spectra(g):
    """parallax-style subset: per adduct the two spectra with most peaks, at most 12; 120 peaks each."""
    rows = []
    for r in g.itertuples(index=False):
        mz = np.asarray(r.mzs, dtype=float).ravel()
        it = np.asarray(r.its, dtype=float).ravel()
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


def main(limit=None):
    t0 = time.time()
    c41 = load_c41_w()
    Q, spectra = n1.load_lists(c41, "san")
    if limit:
        Q = Q[:limit]
    spmap = {qk: query_spectra(g) for qk, g in spectra.items()}
    cache = {}
    frag.warmup()
    out = {}
    for i, d in enumerate(Q):
        qk = d["qk"]
        spec = spmap.get(qk) or []
        cache_local = cache
        cov = frag.score_molecule(spec, d["S"], cfg=None, cache=cache_local)
        cov = [float("nan") if v is None else float(v) for v in cov]
        out[qk] = dict(smiles=list(d["S"]), cov=cov, n_spec=len(spec))
        if (i + 1) % 10 == 0:
            print(f"{i+1}/{len(Q)} {round(time.time()-t0,1)}s cache={len(cache)}", flush=True)
    nan = sum(np.isnan(v).sum() for v in (np.asarray(x["cov"], float) for x in out.values()))
    print("lists", len(out), "nan cov", int(nan), "seconds", round(time.time() - t0, 1))
    with open(W / "t12_subf_cov.pkl", "wb") as f:
        pickle.dump(out, f)
    print("wrote", W / "t12_subf_cov.pkl")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
