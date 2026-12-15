"""Retrain hardbench model "c" (eval_gl c_all: LGBM lambdarank on the top-20 lists + GLACIER) with the feature-parity
set of rrk_lib (window-dependent features replaced by top-20 list versions), same folds / params as eval_gl, and
compare it out-of-fold with the original c_all and the GLACIER-inclusive rule baseline b_gl1.0 (work/hbglacier/ranks).

  variants: rrk  = rrk_lib.model_features (dropped 4 window features, + 4 list versions)
            drop = the same without the 4 list versions (pure drop)
Final model: variant rrk fitted on ALL np molecules (every fold) -> analysis/rrk/rrk_model.txt (+ sha256 in report).

python analysis/rrk/train_rrk.py  -> work/rrk/report.json, ranks.parquet, rrk_model.txt, D_rrk.parquet
"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = 'C:/Users/adity/Downloads/Enveda'
OUT = f'{ROOT}/work/rrk'
sys.path.insert(0, f'{ROOT}/analysis/hbglacier')
sys.path.insert(0, f'{ROOT}/analysis/hardbench')
sys.path.insert(0, f'{ROOT}/analysis/hardbench/vendor')
sys.path.insert(0, f'{ROOT}/analysis/rrk')
import eval_gl as E  # noqa: E402
import train_rank as tr  # noqa: E402
import rr_features as rf  # noqa: E402
import rrk_lib as L  # noqa: E402
import build_bench as bb  # noqa: E402


def fingerprints(smiles):
    feat = bb.san_mod()['features']
    cache = {}
    out = np.zeros((len(smiles), 2048), bool)
    for i, s in enumerate(smiles):
        if s not in cache:
            cache[s] = np.asarray(feat.structure(s, 2048)[-1]) > 0
        out[i] = cache[s]
    return out


def build():
    p = f'{OUT}/D_rrk.parquet'
    if os.path.exists(p):
        D = pd.read_parquet(p)
        return D, L.model_features(rf)
    gl = E.load_gl(f'{E.OUT}/scores_gl_stock.json')
    D, _, _ = E.build(gl)                               # top-20 lists, base order, raw + gl (+ the old _c/_z)
    D = D.sort_values(['mid', 'base_rank'], kind='stable').reset_index(drop=True)
    keep = ['mid', 'pid', 'is_truth', 'stratum', 'formula', 'smiles', 'base', 'base_rank', 'gl'] + \
           [c for c in L.raw_features(rf) if c in D.columns]
    D = D[keep].copy()
    fps = fingerprints(D.smiles.tolist())
    D, feats = L.list_features(D, fps, rf)
    os.makedirs(OUT, exist_ok=True)
    D.to_parquet(p, index=False)
    np.save(f'{OUT}/fps.npy', np.packbits(fps, axis=1))
    return D, feats


def oof(D, feats, scheme, tag):
    fm, names = E.folds(D, scheme)
    Dn = D[D.stratum == 'np'].copy(); Dt = D[D.stratum == 'tims'].copy()
    Dn['fold'] = Dn.mid.map(fm)
    pred = pd.Series(np.nan, index=D.index); models = []
    for f, nm in enumerate(names):
        te = Dn.fold == f
        b = tr.fit(Dn[~te], feats); models.append(b)
        pred[Dn.index[te]] = b.predict(Dn.loc[te, feats].values.astype(np.float32))
        print(f'  {tag} {scheme} {nm}', flush=True)
    if scheme == 'scaffold':
        pred[Dt.index] = np.mean([b.predict(Dt[feats].values.astype(np.float32)) for b in models], axis=0)
        imp = pd.Series(np.mean([b.feature_importance('gain') for b in models], 0), index=feats).sort_values(ascending=False)
        print(f'  {tag} top features', {k: round(float(v)) for k, v in imp.head(12).items()}, flush=True)
    return pd.Series({m: E.rank_of(g.p.values, g.is_truth.values) for m, g in D.assign(p=pred).groupby('mid', sort=False)
                      if not g.p.isna().all()})


def main():
    D, feats = build()
    f_drop = [f for f in feats if not any(f.startswith(n) for n in L.NEW_LIST)]
    print('molecules', D.mid.nunique(), 'rows', len(D), '| features rrk', len(feats), 'drop', len(f_drop), flush=True)
    R0 = pd.read_parquet(f'{E.OUT}/ranks.parquet')
    M = pd.read_parquet(f'{tr.OUT}/bench_hard_mols.parquet').set_index('mid')
    rep = dict(n_feats=len(feats), n_feats_drop=len(f_drop), dropped=list(L.DROPPED), added=list(L.NEW_LIST))
    allR = []
    for scheme in ('scaffold', 'library'):
        Rs = R0[R0.scheme == scheme].copy()
        Rs['rrk'] = oof(D, feats, scheme, 'rrk')
        Rs['drop'] = oof(D, f_drop, scheme, 'drop')
        allR.append(Rs.assign(scheme=scheme))
        cols = ['base', 'a_rr8', 'b_gl1.0', 'c_all', 'rrk', 'drop']
        pairs = [('rrk', 'b_gl1.0'), ('drop', 'b_gl1.0'), ('rrk', 'c_all'), ('c_all', 'b_gl1.0')]
        blocks = {}
        for name, sel in [('np_clean', (Rs.stratum == 'np') & Rs.msg_clean), ('np_all', Rs.stratum == 'np'),
                          ('tims_all', Rs.stratum == 'tims')]:
            if scheme == 'library' and name.startswith('tims'):
                continue
            T = Rs[sel].dropna(subset=['rrk', 'c_all'])
            blocks[name] = E.summary(T, cols, pairs)
            x = blocks[name]
            print(f'{scheme} {name:9s} n {x["n"]:4d} | ' + ' '.join(f'{c} {x[c]["MRR"]:.4f}/{x[c]["top1"]:.3f}' for c in cols))
            for a, b in pairs:
                p = x[f'{a}-{b}']
                print(f'     {a}-{b} {p["dMRR"]:+.4f} {p["dMRR_ci"]} top1 {p["dtop1"]:+.4f} W/L {p["wins"]}/{p["losses"]}')
        rep[scheme] = blocks
    pd.concat(allR).to_parquet(f'{OUT}/ranks.parquet')
    # final model: every np molecule (all folds), same params / rounds
    b = tr.fit(D[D.stratum == 'np'], feats)
    txt = b.model_to_string()
    open(f'{ROOT}/analysis/rrk/rrk_model.txt', 'w', newline='\n').write(txt)
    rep['final_model'] = dict(train_molecules=int(D[D.stratum == 'np'].mid.nunique()), trees=b.num_trees(),
                              sha256=hashlib.sha256(txt.encode()).hexdigest(), n_features=len(feats))
    assert b.feature_name() == [f'Column_{i}' for i in range(len(feats))] or len(b.feature_name()) == len(feats)
    json.dump(rep, open(f'{OUT}/report.json', 'w'), indent=1)
    json.dump(feats, open(f'{ROOT}/analysis/rrk/rrk_features.json', 'w'))
    print('final model', rep['final_model'])


if __name__ == '__main__':
    main()
