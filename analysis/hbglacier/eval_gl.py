"""Fair test of the hardbench LightGBM whole-order reranker against a GLACIER-inclusive baseline.

Lists: top 20 of base = z(nn_ens) + 0.5 z(pop) per molecule (make_bench.py); truth only if already there
(otherwise every method scores 0 for that molecule; molecules stay in the denominator).
GLACIER: stock, one [M+H]+ spectrum per molecule (score_gl.py). Missing -> z 0 in fusion, NaN as an LGBM feature.

Methods (truth rank inside the top-20 list):
  base      z(nn_ens) + 0.5 z(pop)
  a_rr8     deployed RR8 rail on base (eval_baseline.fused_rr8, alpha 1)
  b_glL     pipeline GLACIER fusion: gl_fuse.rerank_multi (same-formula groups, z(base) + L z(gl), slot-preserving,
            pandas z), then the RR8 rail on that order; L in GL_LAMS. glo_L = the GLACIER fusion without RR8.
  c_*       LGBM lambdarank (train_rank.fit params) on the top-20 lists, all train_rank features recomputed list-relative
            on the top-20 list, + GLACIER (gl, gl_c, gl_z, gl_rank, has_gl). c_all: trained on all np train-fold
            molecules; c_clean: trained only on MSG-train-free train-fold molecules.
  d_*       the same without GLACIER (d_all, d_clean).  d_orig: the existing step2_oof_ens model (full lists) cut to top 20.
CV: scaffold GroupKFold(5) (train_rank's fold map) and leave-one-library-out on np; tims = mean of scaffold models.
MSG-clean = truth key not in the MassSpecGym train fold (judge.py --msg-clean logic).

python analysis/hbglacier/eval_gl.py [--gl work/hbglacier/scores_gl_stock.json] -> work/hbglacier/report.json, ranks.parquet
"""
import argparse
import glob
import json
import sys

import numpy as np
import pandas as pd

ROOT = 'C:/Users/adity/Downloads/Enveda'
OUT = f'{ROOT}/work/hbglacier'
sys.path.insert(0, f'{ROOT}/analysis/hardbench')
sys.path.insert(0, f'{ROOT}/ext/ahmedberatozer__casmi26-glacier')
import eval_baseline as eb  # noqa: E402
import train_rank as tr  # noqa: E402
import gl_fuse  # noqa: E402  (pure python)

GL_LAMS = (1.0, 1.25)
MISS = 999


def load_gl(path):
    files = sorted(glob.glob(path.replace('.json', '_p*.json'))) or [path]
    out = {}
    for f in files:
        out.update(json.load(open(f)))
    return out


def build(gl):
    D, feats = tr.build_features()
    T = pd.read_parquet(f'{OUT}/cands_top20.parquet')[['mid', 'pid', 'base', 'base_rank']]
    raw = [f for f in feats if not (f.endswith('_c') or f.endswith('_z'))]
    D = D[['mid', 'pid', 'is_truth', 'stratum', 'formula', 'src', 'rr8'] + raw].merge(T, on=['mid', 'pid'], how='inner')
    C = pd.read_parquet(f'{tr.OUT}/bench_hard.parquet', columns=['mid', 'pid', 'smiles'])
    D = D.merge(C, on=['mid', 'pid'], how='left')
    D['gl'] = [gl.get(m, {}).get(s, np.nan) for m, s in zip(D.mid, D.smiles)]
    D['has_gl'] = D.groupby('mid').gl.transform(lambda v: float(v.notna().sum() >= 2))
    D['gl_rank'] = D.groupby('mid').gl.rank(ascending=False, pct=True)
    raw = raw + ['gl']
    grp = D.groupby('mid')[raw]
    mu, sd = grp.transform('mean'), grp.transform('std')
    Dc = (D[raw] - mu).add_suffix('_c')
    Dz = ((D[raw] - mu) / (sd + 1e-9)).add_suffix('_z')
    D = pd.concat([D, Dc, Dz], axis=1)
    D = D.sort_values(['mid', 'base_rank'], kind='stable').reset_index(drop=True)
    f_nogl = [f for f in raw if f != 'gl']
    f_nogl = f_nogl + [f + '_c' for f in f_nogl] + [f + '_z' for f in f_nogl]
    f_gl = f_nogl + ['gl', 'gl_c', 'gl_z', 'gl_rank', 'has_gl']
    return D, f_nogl, f_gl


def order_score(order, n):
    sc = np.empty(n); sc[np.array(order)] = -np.arange(n); return sc


def rank_of(score, y):
    return eb.truth_rank(score, y) if y.any() else MISS


def rule_ranks(D):
    rows = []
    for mid, g in D.groupby('mid', sort=False):
        y = g.is_truth.values; n = len(g)
        base = g.base.values                                    # g is in base order
        r = dict(mid=mid, base=rank_of(base, y), a_rr8=rank_of(eb.fused_rr8(g, base), y))
        gd = {s: v for s, v in zip(g.smiles, g.gl) if np.isfinite(v)}
        for L in GL_LAMS:
            o = gl_fuse.rerank_multi(list(g.smiles), None, list(base), list(g.formula), [gd], [L], top_n=n)
            s_gl = order_score(o, n)
            r[f'glo_{L}'] = rank_of(s_gl, y)
            r[f'b_gl{L}'] = rank_of(eb.fused_rr8(g, s_gl), y)
        r['gl_alone'] = rank_of(np.nan_to_num(g.gl.values, nan=-1e9), y) if gd else MISS
        rows.append(r)
    return pd.DataFrame(rows).set_index('mid')


def folds(D, scheme):
    scaf, lib = tr.groups_of(D)
    mids = np.array(sorted(D[D.stratum == 'np'].mid.unique()))
    # train_rank's fold map is defined on all 2,342 np molecules (same here: every molecule has a top-20 list)
    if scheme == 'scaffold':
        gk = scaf.reindex(mids).values
        ug = np.unique(gk); rng = np.random.default_rng(0); rng.shuffle(ug)
        fg = {g: i % 5 for i, g in enumerate(ug)}
        return dict(zip(mids, [fg[g] for g in gk])), [f'scaf{i}' for i in range(5)]
    gk = lib.reindex(mids).values
    names = sorted(np.unique(gk))
    return dict(zip(mids, [names.index(g) for g in gk])), names


def model_ranks(D, feats, scheme, train_mask_mid=None, tag=''):
    """OOF model score per row (np), tims = mean of scaffold models. train_mask_mid: set of mids allowed in training."""
    fm, names = folds(D, scheme)
    Dn = D[D.stratum == 'np'].copy(); Dt = D[D.stratum == 'tims'].copy()
    Dn['fold'] = Dn.mid.map(fm)
    pred = pd.Series(np.nan, index=D.index)
    models = []
    for f, nm in enumerate(names):
        te = Dn.fold == f
        trn = Dn[~te]
        if train_mask_mid is not None:
            trn = trn[trn.mid.isin(train_mask_mid)]
        b = tr.fit(trn, feats); models.append(b)
        pred[Dn.index[te]] = b.predict(Dn.loc[te, feats].values.astype(np.float32))
        print(f'  {tag} {scheme} {nm} fitted (train mols {trn.mid.nunique()})', flush=True)
    if scheme == 'scaffold':
        pred[Dt.index] = np.mean([b.predict(Dt[feats].values.astype(np.float32)) for b in models], axis=0)
        imp = pd.Series(np.mean([b.feature_importance('gain') for b in models], 0), index=feats).sort_values(ascending=False)
        print(f'  {tag} top features', {k: round(float(v)) for k, v in imp.head(12).items()}, flush=True)
    out = {}
    for mid, g in D.assign(p=pred).groupby('mid', sort=False):
        if g.p.isna().all():
            continue
        out[mid] = rank_of(g.p.values, g.is_truth.values)
    return pd.Series(out)


def rr(r):
    return tr.rr(r)


def summary(T, cols, pairs):
    o = dict(n=int(len(T)), truth_in_top20=round(float((T.base < MISS).mean()), 4))
    for c in cols:
        o[c] = dict(MRR=round(float(rr(T[c]).mean()), 4), top1=round(float((T[c] == 1).mean()), 4))
    for a, b in pairs:
        p = tr.paired(T, a, b)
        ra, rb = rr(T[a]), rr(T[b])
        p.update(wins=int((ra > rb).sum()), losses=int((ra < rb).sum()),
                 rank1_gained=int(((T[a] == 1) & (T[b] != 1)).sum()), rank1_lost=int(((T[a] != 1) & (T[b] == 1)).sum()))
        o[f'{a}-{b}'] = p
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gl', default=f'{OUT}/scores_gl_stock.json')
    ap.add_argument('--schemes', default='scaffold,library')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    gl = load_gl(a.gl)
    D, f_nogl, f_gl = build(gl)
    M = pd.read_parquet(f'{tr.OUT}/bench_hard_mols.parquet').set_index('mid')
    msg = pd.read_csv(f'{ROOT}/ext/massspecgym/MassSpecGym.tsv', sep='\t', usecols=['inchikey', 'fold'])
    msg_train = set(msg.inchikey.str[:14][msg.fold == 'train'])
    clean = set(M.index[~M.key.str[:14].isin(msg_train)])
    print('molecules', D.mid.nunique(), '| GLACIER-scored molecules', int(D.groupby('mid').has_gl.max().sum()),
          '| MSG-clean', len(clean & set(D.mid)), flush=True)
    R = rule_ranks(D)
    O = pd.read_parquet(f'{tr.OUT}/step2_oof_ens.parquet')
    rep = dict(n_feats_nogl=len(f_nogl), n_feats_gl=len(f_gl))
    allR = {}
    for scheme in a.schemes.split(','):
        Rs = R.copy()
        Rs['c_all'] = model_ranks(D, f_gl, scheme, tag='c_all')
        Rs['d_all'] = model_ranks(D, f_nogl, scheme, tag='d_all')
        Rs['c_clean'] = model_ranks(D, f_gl, scheme, train_mask_mid=clean, tag='c_clean')
        Rs['d_clean'] = model_ranks(D, f_nogl, scheme, train_mask_mid=clean, tag='d_clean')
        Os = O[O.scheme == scheme][['mid', 'pid', 'model']]
        Dd = D[['mid', 'pid', 'is_truth']].merge(Os, on=['mid', 'pid'], how='left')
        Rs['d_orig'] = pd.Series({m: rank_of(g.model.values, g.is_truth.values) for m, g in Dd.groupby('mid') if g.model.notna().all()})
        Rs = Rs.join(M[['stratum']])
        Rs['msg_clean'] = Rs.index.isin(clean)
        Rs['has_gl'] = D.groupby('mid').has_gl.max().reindex(Rs.index).values
        allR[scheme] = Rs
        bcols = [f'b_gl{L}' for L in GL_LAMS]
        cols = ['base', 'a_rr8'] + [f'glo_{L}' for L in GL_LAMS] + bcols + ['gl_alone', 'c_all', 'c_clean', 'd_all', 'd_clean', 'd_orig']
        pairs = [(c, b) for c in ('c_all', 'c_clean', 'd_all', 'd_clean') for b in bcols] + [(b, 'a_rr8') for b in bcols]
        blocks = {}
        for name, sel in [('np_clean', (Rs.stratum == 'np') & Rs.msg_clean), ('np_all', Rs.stratum == 'np'),
                          ('np_clean_glcovered', (Rs.stratum == 'np') & Rs.msg_clean & (Rs.has_gl > 0)),
                          ('tims_clean', (Rs.stratum == 'tims') & Rs.msg_clean), ('tims_all', Rs.stratum == 'tims')]:
            T = Rs[sel]
            if scheme == 'library' and name.startswith('tims'):
                continue
            T = T.dropna(subset=['c_all', 'd_all'])
            if len(T):
                blocks[name] = summary(T, cols, pairs)
                x = blocks[name]
                print(f'{scheme} {name:20s} n {x["n"]:4d} | ' + ' '.join(f'{c} {x[c]["MRR"]:.4f}/{x[c]["top1"]:.3f}' for c in cols), flush=True)
                for c in ('c_all', 'c_clean', 'd_all'):
                    p = x[f'{c}-b_gl1.0']
                    print(f'     {c}-b_gl1.0 {p["dMRR"]:+.4f} {p["dMRR_ci"]} top1 {p["dtop1"]:+.4f} W/L {p["wins"]}/{p["losses"]} r1 +{p["rank1_gained"]}/-{p["rank1_lost"]}', flush=True)
        rep[scheme] = blocks
    pd.concat([v.assign(scheme=k) for k, v in allR.items()]).to_parquet(f'{OUT}/ranks{a.tag}.parquet')
    json.dump(rep, open(f'{OUT}/report{a.tag}.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
