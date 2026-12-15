"""Learned isomer scorer on the isomer bench (2026-10-24): LightGBM LambdaRank over per-candidate features, evaluated
LEAVE-ONE-LIBRARY-OUT (train on 5 libraries, score the 6th), against the hand fusion z(pop) + 1.5 z(GLACIER) + 0.5 z(MetFrag).

Features per candidate (z-scored within the molecule unless noted):
  pop, glacier (stock+ft2 mean), glacier_stock, glacier_ft2, has_glacier (0/1), metfrag, metfrag_base,
  e1 (intensity share explained by the precursor / 1-bond pieces), e2 (... up to 2-bond pieces), top5 (share of the 5
  largest peaks explained), nfrag (log number of distinct piece masses: a chance-explanation control),
  nl_match / nl_contra (observed neutral losses the candidate can / cannot explain by a matching group: water, CO2,
  formic acid, methanol, ammonia, acetyl, CO, hexose, deoxyhexose, pentose, glucuronide; raw counts),
  rank_pop / rank_glacier (within-molecule rank / n).

python analysis/isobench/ltr_bench.py [--procs 7]
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = r'C:/Users/adity/Downloads/Enveda'
B = f'{ROOT}/work/isobench'
sys.path.insert(0, f'{ROOT}/analysis/isobench')
import eval_bench as E  # noqa: E402

LOSSES = {  # name: (neutral mass, SMARTS of the group that can lose it)
    'H2O': (18.010565, '[OX2H]'),
    'CO2': (43.989829, '[CX3](=O)[OX2H1]'),
    'HCOOH': (46.005479, '[CX3](=O)[OX2H1]'),
    'CH3OH': (32.026215, '[CH3][OX2]'),
    'NH3': (17.026549, '[NX3;H2;!$(NC=O)]'),
    'C2H2O': (42.010565, '[CH3][CX3](=O)[O,N]'),
    'CO': (27.994915, '[CX3]=O'),
    'hexose': (162.052824, '[OX2;R]1[CX4;R][CX4;R]([OX2H])[CX4;R]([OX2H])[CX4;R]([OX2H])[CX4;R]1'),
    'deoxyhexose': (146.057909, '[OX2;R]1[CX4;R]([CH3])[CX4;R]([OX2H])[CX4;R]([OX2H])[CX4;R]([OX2H])[CX4;R]1'),
    'pentose': (132.042259, '[OX2;R]1[CX4;R][CX4;R]([OX2H])[CX4;R]([OX2H])[CX4;R]1'),
    'glucuronide': (176.032088, '[OX2;R]1[CX4;R]([CX3](=O)[OX2H1])[CX4;R]([OX2H])[CX4;R]([OX2H])[CX4;R]([OX2H])[CX4;R]1'),
}
NL_TOL = 0.01
_F = {}


def _init():
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    E._init()
    _F['fr'] = E._F['m']
    _F['pat'] = {k: Chem.MolFromSmarts(s) for k, (_, s) in LOSSES.items()}


def feat_job(mol):
    from rdkit import Chem
    fr = _F['fr']
    c = fr.resolve_cfg(None)
    preps = [p for p in (fr._prep_spectrum(s, c) for s in E._spectra(mol)) if p is not None]
    obs = set()                                   # observed neutral losses (any spectrum, top 30 peaks)
    for s in mol['spectra']:
        mz = np.asarray(s['mz'], float); it = np.asarray(s['it'], float)
        top = mz[np.argsort(-it)[:30]]
        for k, (L, _) in LOSSES.items():
            if np.any(np.abs((s['prec'] - top) - L) < NL_TOL):
                obs.add(k)
    rows = []
    for cd in mol['cands']:
        smi = cd['smiles']
        lv = fr._levels_cached(smi, c, {})
        r = dict(mid=mol['mid'], smiles=smi, truth=int(cd['truth']))
        if lv is None or not preps:
            r.update(e1=np.nan, e2=np.nan, top5=np.nan, nfrag=np.nan)
        else:
            r['e1'] = float(np.mean([fr._score_spectrum(lv, [1.0, 1.0, 0.0], p, c['tol']) for p in preps]))
            r['e2'] = float(np.mean([fr._score_spectrum(lv, [1.0, 1.0, 1.0], p, c['tol']) for p in preps]))
            t5 = []
            for p in preps:
                iw, q, ns, npk = p
                keep = np.argsort(-iw)[:5]
                m5 = np.zeros(npk, bool); m5[keep] = True
                iw5 = np.where(m5, iw, 0.0); iw5 = iw5 / iw5.sum()
                t5.append(fr._score_spectrum(lv, [1.0, 1.0, 1.0], (iw5, q, ns, npk), c['tol']))
            r['top5'] = float(np.mean(t5))
            r['nfrag'] = float(np.log1p(sum(len(a) for a in lv)))
        m = Chem.MolFromSmiles(smi)
        has = {k for k, p in _F['pat'].items() if m is not None and m.HasSubstructMatch(p)}
        r['nl_match'] = len(obs & has); r['nl_contra'] = len(obs - has)
        rows.append(r)
    return rows


def build_features(mols, S, procs):
    path = f'{B}/features.parquet'
    if os.path.exists(path):
        return pd.read_parquet(path)
    t0 = time.time()
    with Pool(procs, initializer=_init) as P:
        rows = [r for rs in P.imap_unordered(feat_job, mols, chunksize=2) for r in rs]
    df = pd.DataFrame(rows)
    lib = {m['mid']: m['lib'] for m in mols}
    pop = {(m['mid'], c['smiles']): c['pop'] for m in mols for c in m['cands']}
    df['lib'] = df.mid.map(lib)
    df['pop'] = [pop[(a, b)] for a, b in zip(df.mid, df.smiles)]
    for n in ('glacier', 'glacier_stock', 'glacier_ft2', 'metfrag', 'metfrag_base'):
        df[n] = [(S[n].get(a) or {}).get(b) for a, b in zip(df.mid, df.smiles)]
        df[n] = pd.to_numeric(df[n], errors='coerce')
    df.to_parquet(path)
    print('features', df.shape, f'{time.time() - t0:.0f}s', flush=True)
    return df


ZCOLS = ['pop', 'glacier', 'glacier_stock', 'glacier_ft2', 'metfrag', 'metfrag_base', 'e1', 'e2', 'top5', 'nfrag']


def prepare(df):
    df = df.copy()
    df['has_glacier'] = df.groupby('mid').glacier.transform(lambda v: float(v.notna().any()))
    for col in ZCOLS:
        df['z_' + col] = df.groupby('mid')[col].transform(lambda v: pd.Series(E.z(v.values), index=v.index))
    df['rank_pop'] = df.groupby('mid')['pop'].rank(ascending=False, pct=True)
    df['rank_glacier'] = df.groupby('mid')['glacier'].rank(ascending=False, pct=True).fillna(1.0)
    df['nl_match_rel'] = df.nl_match - df.groupby('mid').nl_match.transform('mean')
    df['nl_contra_rel'] = df.nl_contra - df.groupby('mid').nl_contra.transform('mean')
    n = df.groupby('mid').smiles.transform('size')
    # leak guard: a truth missing from the PubChem tier is the ONLY candidate without a popularity value -> drop
    # those molecules (in the pipeline every candidate has a prior)
    bad = set(df.mid[(df.truth == 1) & df['pop'].isna()])
    return df[(n >= 2) & ~df.mid.isin(bad)]


def mrr_of(df, score):
    out = {}
    for mid, g in df.assign(_s=score).groupby('mid', sort=False):
        ti = int(np.argmax(g.truth.values))
        out[mid] = E.rr(g._s.values, ti)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--procs', type=int, default=7); a = ap.parse_args()
    import lightgbm as lgb
    mols = json.load(open(f'{B}/bench.json'))
    S = E.load_scores()
    df = prepare(build_features(mols, S, a.procs))
    feats = ['z_' + c for c in ZCOLS] + ['has_glacier', 'rank_pop', 'rank_glacier', 'nl_match', 'nl_contra',
                                         'nl_match_rel', 'nl_contra_rel']
    libs = sorted(df.lib.unique())
    hand = df.z_pop + 1.5 * df.z_glacier + 0.5 * df.z_metfrag
    res = {'hand pop+1.5g+0.5f': mrr_of(df, hand)}
    for tag, cols in (('ltr all features', feats),
                      ('ltr no neutral-loss', [f for f in feats if not f.startswith('nl_')]),
                      ('ltr pop+glacier+metfrag only', ['z_pop', 'z_glacier', 'z_metfrag', 'has_glacier'])):
        pred = pd.Series(np.nan, index=df.index)
        for lib in libs:
            tr, te = df[df.lib != lib], df[df.lib == lib]
            tr = tr.sort_values('mid', kind='stable'); grp = tr.groupby('mid', sort=False).size().values
            mdl = lgb.LGBMRanker(objective='lambdarank', n_estimators=300, learning_rate=0.03, num_leaves=15,
                                 min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                 reg_lambda=1.0, random_state=0, verbose=-1)
            mdl.fit(tr[cols], tr.truth, group=grp)
            pred.loc[te.index] = mdl.predict(te[cols])
        res[tag] = mrr_of(df, pred.values)
    lib_of = df.drop_duplicates('mid').set_index('mid').lib
    print(f"{'scorer (leave-one-library-out)':34s}" + ''.join(f'{l[:9]:>10s}' for l in libs) + f"{'ALL':>8s}")
    for tag, r in res.items():
        s = pd.Series(r)
        print(f'{tag:34s}' + ''.join(f'{s[lib_of[s.index] == l].mean():10.4f}' for l in libs) + f'{s.mean():8.4f}')
    base = pd.Series(res['hand pop+1.5g+0.5f'])   # paired difference vs the hand fusion, bootstrap 95% over molecules
    rng = np.random.default_rng(0)
    for tag in list(res)[1:]:
        d = (pd.Series(res[tag]) - base).values
        bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
        print(f'{tag}: mean diff vs hand {d.mean():+.4f}  95% [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]')


if __name__ == '__main__':
    main()
