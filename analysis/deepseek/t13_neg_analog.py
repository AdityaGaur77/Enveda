"""T13_NEG step 3: run the shipped analog channel (offline) on the 11 r5 negative-mode-only lists.

Builds the analog library from data/train.parquet (enveda-180 skipped, as the cell), proposes
mass-shifted-neighbour analogs for each neg-only query, ranks them with analog_ranker3 (no fpnet
logits available offline -> the cell's own fallback), and prices an insert at the cell's slots
(2,4,6) on the r5 proxy list. Caches per-molecule candidates to work/t13_neg_analog.json.
"""
import json, os, pickle, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(r'C:/Users/adity/Downloads/Enveda')
W = R / 'analysis/deepseek/work'
SRC = R / 'analysis/deepseek/p524_kaggle_out/analog_src'
CACHE = W / 't13_neg_analog.json'
LIBCACHE = W / 't13_anlib.pkl'
sys.path.insert(0, str(SRC))

import analog_core as ac
import lightgbm as lgb

MODEL = lgb.Booster(model_file=str(SRC / 'analog_ranker3.txt'))
FEATS = MODEL.feature_name()


def build_lib():
    if LIBCACHE.exists():
        t = time.time()
        lib = pickle.loads(LIBCACHE.read_bytes())
        print('lib cached', len(lib.prec), 'spectra', time.time() - t, flush=True)
        return lib
    t = time.time()
    lib = ac.library_from_parquet(str(R / 'data/train.parquet'))
    print('lib built', len(lib.prec), 'spectra', time.time() - t, flush=True)
    LIBCACHE.write_bytes(pickle.dumps(lib, protocol=4))
    return lib


def main():
    sp = pd.read_parquet(W / 'r5_spectra.parquet')
    sp['key'] = sp.key.astype(str)
    clean = pd.read_parquet(W / 'r5_clean150.parquet')
    cleankeys = set(clean.key.astype(str))
    sp = sp[sp.key.isin(cleankeys)]
    neg = sorted(q for q, g in sp.groupby('key')
                 if all(str(p).strip().lower()[:1] in ('n', '-') for p in g.pol.astype(str)))
    print('neg-only', len(neg), flush=True)

    if CACHE.exists():
        out = json.loads(CACHE.read_text())
    else:
        out = {}

    lib = build_lib()
    for qk in neg:
        if qk in out:
            continue
        t = time.time()
        g = sp[sp.key == qk]
        qspecs = []
        for r in g.itertuples(index=False):
            m, i = ac.top_peaks(r.mzs, r.its, r.precursor_mz)
            if len(m) >= 3:
                qspecs.append((str(r.adduct), float(r.precursor_mz), m, i))
        dm, dstruct = ac.direct_match(lib, qspecs)
        nb = ac.neighbours(lib, qspecs)
        cands = ac.generate_candidates(lib, nb) if nb else None
        rec = dict(qk=qk, dm=float(dm), n_nb=len(nb), n_cands=0 if cands is None else int(len(cands)),
                   smiles=[], ik14=[], pred=[], max_sc=[], frag=[], min_rank=[])
        if cands is not None and len(cands):
            f = ac.features(cands, qspecs, frag_cache={})
            f = ac.add_fp_features(f, None, None, None)
            f['pred'] = MODEL.predict(f[FEATS])
            f = f.sort_values('pred', ascending=False).drop_duplicates('ik14')
            rec.update(n_cands=int(len(f)), smiles=f.smiles.tolist(), ik14=f.ik14.astype(str).tolist(),
                       pred=[float(x) for x in f.pred], max_sc=[float(x) for x in f.max_sc],
                       frag=[None if pd.isna(x) else float(x) for x in f.frag],
                       min_rank=[int(x) for x in f.min_rank])
        out[qk] = rec
        print(qk, 'dm %.3f' % dm, 'nb', len(nb), 'cands', rec['n_cands'], '%.0fs' % (time.time() - t), flush=True)
        CACHE.write_text(json.dumps(out, indent=1))
    print('wrote', CACHE)


if __name__ == '__main__':
    main()
