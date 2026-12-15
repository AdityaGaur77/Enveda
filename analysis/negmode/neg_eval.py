"""Negative-mode isomer evidence on the hard bench (work/hardbench), CPU only, local only.

Question: does evidence from NEGATIVE-mode spectra ([M-H]-, [M+CH2O2-H]-, [M+Cl]-) re-rank same-formula isomers
better than the production-like baseline that has no negative forward evidence?

Per (molecule, candidate), from bench_hard_spec.parquet (per-spectrum vendor RR8 / MetFrag-lite features, computed with
the right negative charge carriers by vendor/frag_rescore._carriers), averaged over the molecule's spectra of one polarity
(polarity from the adduct sign):
  (a) frag_neg   : MetFrag-lite default score (frag_def) over negative spectra
  (b) rule_neg   : neutral-loss rules over negative spectra = sum(loss_*_agree) - sum(loss_*_clash)
                   (hexose 162, dHex 146, pentose 132, GlcA 176, CO2 44, H2O, HCOOH, CH3, CH3OH, ketene, SO3, CO, NH3)
  (c) lgbm       : LightGBM lambdarank (scaffold CV) on list-z negative-mode features; compared with the same model
                   without the negative features (only difference = negative features)
Baselines (z within the molecule's candidate list):
  B0 = z(nn_ens) + 0.5 z(pop)          nn_ens = 0.5 z(sanpier nn) + 0.5 z(control nn); nn averages ALL spectra
  B1 = B0 + w_pos z(frag_pos)          positive-mode fragment evidence = stand-in for GLACIER (bench has no GLACIER)
Weights for the added term are picked on the 4 training scaffold folds (grid) and applied to the held-out fold.
Molecules without negative spectra get no change (term = 0).

py -3.11 -I -X utf8 analysis/negmode/neg_eval.py
"""
import json
import sys

import numpy as np
import pandas as pd

ROOT = 'C:/Users/adity/Downloads/Enveda'
HB = f'{ROOT}/work/hardbench'
OUT = f'{ROOT}/work/negmode'
sys.path.insert(0, f'{ROOT}/analysis/hardbench/vendor')
import rr_features as rf  # noqa: E402

GRID = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5]


def zlist(df, col):
    g = df.groupby('mid')[col]
    mu, sd = g.transform('mean'), g.transform(lambda v: v.std(ddof=0))
    return ((df[col] - mu) / (sd + 1e-9)).fillna(0.0)


def build():
    C = pd.read_parquet(f'{HB}/bench_hard.parquet', columns=['mid', 'pid', 'is_truth', 'stratum', 'nn', 'nn_ctrl', 'pop',
                                                             'formula', 'formula_match_DIAG'])
    SP = pd.read_parquet(f'{HB}/bench_hard_spec.parquet')
    M = pd.read_parquet(f'{HB}/bench_hard_mols.parquet').set_index('mid')
    SP['neg'] = SP.adduct.astype(str).str.endswith('-')
    agree = [c for c in rf.LOSS_FEATURES if c.endswith('_agree')]
    clash = [c for c in rf.LOSS_FEATURES if c.endswith('_clash')]
    SP['rule'] = SP[agree].sum(1) - SP[clash].sum(1)
    sfeat = ['frag_def', 'frag_base', 'expl_k2_lin', 'expl_k1_lin', 'expl_k2_sqrt', 'top5_k2', 'top10_k2', 'h0_share',
             'k2_only_share', 'rule', 'nn', 'nn_ctrl'] + rf.LOSS_FEATURES
    A = []
    for flag, tag in ((False, 'pos'), (True, 'neg')):
        A.append(SP[SP.neg == flag].groupby(['mid', 'pid'])[sfeat].mean().add_suffix(f'_{tag}'))
    A = pd.concat(A, axis=1).reset_index()
    D = C.merge(A, on=['mid', 'pid'], how='left').sort_values(['mid', 'pid']).reset_index(drop=True)
    D['nn_ens'] = 0.5 * zlist(D, 'nn') + 0.5 * zlist(D, 'nn_ctrl')
    D['B0'] = zlist(D, 'nn_ens') + 0.5 * zlist(D, 'pop')
    for c in [f'{f}_{t}' for f in sfeat for t in ('pos', 'neg')]:
        D[c + '_z'] = zlist(D, c)               # NaN (no spectra of that polarity) -> 0
    S1 = SP.drop_duplicates(['mid', 'spec'])
    nspec = S1.groupby('mid').neg.agg(['sum', 'size'])
    M['n_neg'] = nspec['sum'].reindex(M.index).fillna(0).astype(int)
    M['n_pos'] = (nspec['size'] - nspec['sum']).reindex(M.index).fillna(0).astype(int)
    scaf = M.scaffold.where(M.scaffold.astype(str) != '', M.index.to_series())
    return D, M, scaf, sfeat


def ranks(D, score):
    s = pd.DataFrame({'mid': D.mid.values, 'y': D.is_truth.values, 's': np.asarray(score, float)})
    t = s[s.y == 1].set_index('mid').s
    s['b'] = s.s.values > t.reindex(s.mid).values
    return s.groupby('mid').b.sum() + 1


def rrv(r):
    r = np.asarray(r, float)
    return np.where(r <= 25, 1.0 / r, 0.0)


def mrr_of(D, score):
    return rrv(ranks(D, score)).mean()


def paired(ra, rb, n_boot=4000, seed=0):
    a, b = rrv(ra), rrv(rb)
    d = a - b
    t = (np.asarray(ra) == 1).astype(float) - (np.asarray(rb) == 1).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    bd, bt = d[idx].mean(1), t[idx].mean(1)
    q = lambda x: [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]
    return dict(n=int(len(d)), MRR_base=round(float(b.mean()), 4), MRR_new=round(float(a.mean()), 4),
                top1_base=round(float((np.asarray(rb) == 1).mean()), 4), top1_new=round(float((np.asarray(ra) == 1).mean()), 4),
                dMRR=round(float(d.mean()), 4), dMRR_ci=q(bd), dtop1=round(float(t.mean()), 4), dtop1_ci=q(bt),
                better=int((d > 0).sum()), worse=int((d < 0).sum()))


def folds(scaf, mids, k=5):
    from sklearn.model_selection import GroupKFold
    mids = np.asarray(mids)
    return [(mids[tr], mids[te]) for tr, te in GroupKFold(k).split(mids, groups=scaf.reindex(mids).values)]


def best_w(D, base, term, mask):
    return max(GRID, key=lambda w: mrr_of(D[mask], (base + w * term)[mask]))


def cv_weight(D, base, term, F):
    """Pick w on train folds (grid), apply to the test fold. Rows outside all folds keep `base`."""
    out = np.array(base, float).copy()
    ws = []
    for tr, te in F:
        w = best_w(D, base, term, D.mid.isin(tr).values)
        ws.append(w)
        mte = D.mid.isin(te).values
        out[mte] = (base + w * term)[mte]
    return out, ws


def lgbm_oof(D, feats, F):
    import lightgbm as lgb
    params = dict(objective='lambdarank', metric='ndcg', ndcg_eval_at=[1, 3], learning_rate=0.03, num_leaves=15,
                  min_data_in_leaf=50, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
                  lambdarank_truncation_level=20, verbose=-1, seed=0, num_threads=14)
    out = np.full(len(D), np.nan)
    for tr, te in F:
        Dtr = D[D.mid.isin(tr)]
        q = Dtr.groupby('mid', sort=False).size().values
        mdl = lgb.train(params, lgb.Dataset(Dtr[feats].values.astype(np.float32), Dtr.is_truth.values, group=q),
                        num_boost_round=300)
        mte = D.mid.isin(te).values
        out[mte] = mdl.predict(D.loc[mte, feats].values.astype(np.float32))
    return out


def main():
    D, M, scaf, sfeat = build()
    rep = {}
    np_m = M.index[M.stratum == 'np']
    neg_np = M.index[(M.stratum == 'np') & (M.n_neg > 0)]
    tims_neg = M.index[(M.stratum == 'tims') & (M.n_neg > 0)]
    print('np mols', len(np_m), 'np with neg', len(neg_np), 'neg only',
          int(((M.stratum == 'np') & (M.n_neg > 0) & (M.n_pos == 0)).sum()), 'tims with neg', len(tims_neg), flush=True)
    F = folds(scaf, neg_np)          # negative-term weights: learned on np molecules with negative spectra
    Fall = folds(scaf, np_m)
    B0 = D.B0.values
    fpos = D.frag_def_pos_z.values
    B1, w_pos = cv_weight(D, B0, fpos, Fall)
    w_pos_all = best_w(D, B0, fpos, D.mid.isin(np_m).values)
    B1fix = B0 + w_pos_all * fpos                                   # fixed weight: tims transfer
    rep['w_pos_folds'], rep['w_pos_all'] = w_pos, w_pos_all
    terms = dict(frag_neg=D.frag_def_neg_z.values, rule_neg=D.rule_neg_z.values,
                 frag_rule_neg=(D.frag_def_neg_z + D.rule_neg_z).values,
                 nn_neg=(0.5 * D.nn_neg_z + 0.5 * D.nn_ctrl_neg_z).values)
    R = {'B0': ranks(D, B0), 'B1': ranks(D, B1), 'B1fix': ranks(D, B1fix)}
    mneg = D.mid.isin(neg_np).values
    for bname, base, bfix in (('B0', B0, B0), ('B1', B1, B1fix)):
        for tname, term in terms.items():
            s, ws = cv_weight(D, base, term, F)
            R[f'{bname}+{tname}'] = ranks(D, s)
            wf = best_w(D, bfix, term, mneg)
            R[f'{bname}+{tname}_fixed'] = ranks(D, bfix + wf * term)
            rep[f'w_{bname}+{tname}'], rep[f'wfix_{bname}+{tname}'] = ws, wf
            print(bname, tname, 'cv w', ws, 'fixed w', wf, flush=True)
    # (c) learned: identical LightGBM with / without negative features (B1 as an input)
    D['B1'] = B1
    D['B1_z'] = zlist(D, 'B1')
    pos_f = [f'{f}_pos_z' for f in sfeat if f not in ('nn', 'nn_ctrl')]
    neg_f = [f'{f}_neg_z' for f in sfeat]
    Dn = D[mneg].reset_index(drop=True)
    R['lgbm_ctrl'] = ranks(Dn, lgbm_oof(Dn, ['B1_z', 'nn_ens'] + pos_f, F))
    R['lgbm_neg'] = ranks(Dn, lgbm_oof(Dn, ['B1_z', 'nn_ens'] + pos_f + neg_f, F))
    Dn['negonly'] = lgbm_oof(Dn, neg_f, F)
    Dn['negonly_z'] = zlist(Dn, 'negonly')
    s, ws = cv_weight(Dn, Dn.B1.values, Dn.negonly_z.values, F)
    R['B1+lgbm_negonly'] = ranks(Dn, s)
    rep['w_B1+lgbm_negonly'] = ws
    print('lgbm done', ws, flush=True)

    T = pd.DataFrame(R)
    T.index.name = 'mid'
    T.to_parquet(f'{OUT}/neg_ranks.parquet')
    sub = {'np_neg_all': neg_np,
           'np_neg_and_pos': M.index[(M.stratum == 'np') & (M.n_neg > 0) & (M.n_pos > 0)],
           'np_neg_only': M.index[(M.stratum == 'np') & (M.n_neg > 0) & (M.n_pos == 0)],
           'np_all (no-neg mols unchanged)': np_m,
           'tims_neg (timsTOF, fixed weights)': tims_neg}
    cmp = [('B1', 'B0'),
           ('B0+frag_neg', 'B0'), ('B0+rule_neg', 'B0'), ('B0+frag_rule_neg', 'B0'), ('B0+nn_neg', 'B0'),
           ('B1+frag_neg', 'B1'), ('B1+rule_neg', 'B1'), ('B1+frag_rule_neg', 'B1'), ('B1+nn_neg', 'B1'),
           ('lgbm_ctrl', 'B1'), ('lgbm_neg', 'lgbm_ctrl'), ('lgbm_neg', 'B1'), ('B1+lgbm_negonly', 'B1')]
    res = {}
    for sname, mids in sub.items():
        res[sname] = {}
        tims = sname.startswith('tims')
        for a, b in cmp:
            if tims:
                if 'lgbm' in a:
                    continue
                a2 = 'B1fix' if a == 'B1' else a + '_fixed'
                b2 = 'B1fix' if b == 'B1' else b
            else:
                a2, b2 = a, b
            ra, rb = T[a2].reindex(mids), T[b2].reindex(mids)
            if 'lgbm' in a or 'lgbm' in b:       # only defined on neg molecules; others unchanged
                ra = ra.fillna(T['B1'].reindex(mids))
                rb = rb.fillna(T['B1'].reindex(mids))
            res[sname][f'{a} vs {b}'] = paired(ra.values, rb.values)
    rep['results'] = res
    json.dump(rep, open(f'{OUT}/neg_report.json', 'w'), indent=1)
    for sname, r in res.items():
        print('==', sname)
        for k, v in r.items():
            print(f'  {k:26s} n={v["n"]:4d} MRR {v["MRR_base"]:.4f}->{v["MRR_new"]:.4f} d={v["dMRR"]:+.4f} {v["dMRR_ci"]} '
                  f'top1 {v["top1_base"]:.3f}->{v["top1_new"]:.3f} d={v["dtop1"]:+.4f} {v["dtop1_ci"]} +{v["better"]}/-{v["worse"]}')


if __name__ == '__main__':
    main()
