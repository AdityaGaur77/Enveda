"""STEP 2: LightGBM lambdarank isomer discriminator on the hard bench, grouped CV, paired deltas vs baselines.

Features per candidate (all list-relative copies added: minus the list mean, and z within the list):
  RR8 fragment features (49 vendor features + MetFrag-lite default/baseline scores) aggregated over the molecule's
  spectra: mean, max, min, and mean over positive-mode / negative-mode spectra; sanpier neural nn / nn_cos / nn_fp
  (mean and max over spectra); pop; formula_lead (same formula as the window leader), formula_share; mass_ppm; tani_leader.
formula_match_DIAG (vs the truth formula) is a leak (always 1 for the truth) and is never a feature.
Never used: is_truth, key, smiles, src (train/COCONUT origin), tani_truth_DIAG, rr8 (the public model may have been
trained on these molecules), eng/eng_rank (built from nn + pop; redundant).

CV schemes (molecules of stratum 'np'):
  scaffold : GroupKFold(5) on the truth's Murcko scaffold (acyclic -> own group per molecule)
  library  : leave-one-library-out on the molecule's main ingest_lib (small libraries merged into 'other')
The 'tims' stratum (enveda-180, not NPs) is scored by the mean of the scaffold-fold models (instrument transfer).

Report: per fold MRR@25 / top-1 for the model, z(nn)+0.5z(pop), and the deployed RR8 rule; paired deltas with
bootstrap CIs (molecule resampling). Also on 'src-matched' lists (rivals restricted to train-set structures like the
truth), to check the model is not learning "library compound vs COCONUT compound".

python analysis/hardbench/train_rank.py
"""
import json

import numpy as np
import pandas as pd
import lightgbm as lgb

import eval_baseline as eb

OUT = 'C:/Users/adity/Downloads/Enveda/work/hardbench'
BASE_FEATS = None


def build_features():
    C = pd.read_parquet(f'{OUT}/bench_hard.parquet')
    SP = pd.read_parquet(f'{OUT}/bench_hard_spec.parquet')
    import sys
    sys.path.insert(0, 'C:/Users/adity/Downloads/Enveda/analysis/hardbench/vendor')
    import rr_features as rf
    fcols = rf.FEATURE_NAMES + ['frag_def', 'frag_base']
    spec_feats = [c for c in fcols if c not in rf.CAND_FEATURES]
    SP['pos'] = SP['mode'].astype(str).str.lower().eq('positive')
    g = SP.groupby(['mid', 'pid'])
    A = pd.concat([g[spec_feats].mean().add_suffix('_mean'), g[spec_feats].max().add_suffix('_max'),
                   g[spec_feats].min().add_suffix('_min'),
                   g[[c for c in ('nn', 'nn_cos', 'nn_fp', 'nn_ctrl', 'nn_ctrl_cos', 'nn_ctrl_fp') if c in SP]].max().add_suffix('_smax')], axis=1)
    for flag, tag in ((True, 'pos'), (False, 'neg')):
        s = SP[SP.pos == flag].groupby(['mid', 'pid'])[['expl_k2_lin', 'expl_k1_lin', 'frag_def', 'top5_k2', 'nn', 'nn_ctrl']].mean()
        A = A.join(s.add_suffix(f'_{tag}'), how='left')
    A = A.reset_index()
    zg = lambda col: C.groupby('mid')[col].transform(lambda v: (v - v.mean()) / (v.std(ddof=0) + 1e-9))
    C['nn_ens'] = 0.5 * zg('nn') + 0.5 * zg('nn_ctrl')
    D = C[['mid', 'pid', 'is_truth', 'stratum', 'formula', 'formula_lead', 'formula_share', 'src', 'tani_truth_DIAG', 'rr8', 'nn', 'nn_cos',
           'nn_fp', 'nn_ctrl', 'nn_ctrl_cos', 'nn_ctrl_fp', 'nn_ens', 'pop', 'mass_ppm', 'tani_leader'] + rf.CAND_FEATURES].merge(A, on=['mid', 'pid'], how='left')
    raw = [c for c in D.columns if c not in ('mid', 'pid', 'is_truth', 'stratum', 'formula', 'src', 'tani_truth_DIAG', 'rr8')]
    grp = D.groupby('mid')[raw]
    mu, sd = grp.transform('mean'), grp.transform('std')
    Dc = (D[raw] - mu).add_suffix('_c')
    Dz = ((D[raw] - mu) / (sd + 1e-9)).add_suffix('_z')
    D = pd.concat([D, Dc, Dz], axis=1)
    feats = raw + list(Dc.columns) + list(Dz.columns)
    return D, feats


def groups_of(D):
    M = pd.read_parquet(f'{OUT}/bench_hard_mols.parquet').set_index('mid')
    scaf = M.scaffold.where(M.scaffold.astype(str) != '', M.index.to_series())
    lib = M.ingest_lib.where(M.ingest_lib.isin(['gnps', 'riken', 'mona', 'pluskal_ms2', 'msdial', 'massbank']), 'other')
    return scaf, lib


def fit(Dtr, feats, seed=0):
    Dtr = Dtr.sort_values('mid', kind='stable')
    q = Dtr.groupby('mid', sort=False).size().values
    params = dict(objective='lambdarank', metric='ndcg', ndcg_eval_at=[1, 3], learning_rate=0.03, num_leaves=31,
                  min_data_in_leaf=50, feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
                  lambdarank_truncation_level=20, verbose=-1, seed=seed, num_threads=14)
    return lgb.train(params, lgb.Dataset(Dtr[feats].values.astype(np.float32), Dtr.is_truth.values, group=q),
                     num_boost_round=600)


def ranks(D, score_col):
    out = {}
    for mid, g in D.groupby('mid', sort=False):
        out[mid] = eb.truth_rank(g[score_col].values, g.is_truth.values)
    return pd.Series(out)


def score_table(D):
    """Truth ranks for model / nn_pop / rr8 rule on lists D (needs column 'model')."""
    rows = []
    for mid, g in D.groupby('mid', sort=False):
        y = g.is_truth.values
        nnpop = eb.z(g.nn_ens.values) + 0.5 * eb.z(g['pop'].values)      # production-like: z(nn_ens) + 0.5 z(pop)
        rows.append(dict(mid=mid, model=eb.truth_rank(g.model.values, y), nn_pop=eb.truth_rank(nnpop, y),
                         rr8_fused=eb.truth_rank(eb.fused_rr8(g, nnpop), y),
                         model_pop=eb.truth_rank(eb.z(g.model.values) + 0.5 * eb.z(g['pop'].values), y)))
    return pd.DataFrame(rows).set_index('mid')


def rr(r):
    r = np.asarray(r)
    return np.where(r <= 25, 1.0 / r, 0.0)


def paired(T, a, b, n_boot=2000, seed=0):
    d = rr(T[a]) - rr(T[b])
    t = (T[a] == 1).astype(float).values - (T[b] == 1).astype(float).values
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    bd, bt = d[idx].mean(1), t[idx].mean(1)
    return dict(dMRR=round(float(d.mean()), 4), dMRR_ci=[round(float(np.percentile(bd, 2.5)), 4), round(float(np.percentile(bd, 97.5)), 4)],
                dtop1=round(float(t.mean()), 4), dtop1_ci=[round(float(np.percentile(bt, 2.5)), 4), round(float(np.percentile(bt, 97.5)), 4)])


def block(T):
    o = dict(n=int(len(T)))
    for c in ('model', 'model_pop', 'nn_pop', 'rr8_fused'):
        o[c] = dict(MRR=round(float(rr(T[c]).mean()), 4), top1=round(float((T[c] == 1).mean()), 4))
    o['model_vs_nnpop'] = paired(T, 'model', 'nn_pop')
    o['modelpop_vs_nnpop'] = paired(T, 'model_pop', 'nn_pop')
    o['model_vs_rr8'] = paired(T, 'model', 'rr8_fused')
    return o


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--nopop', action='store_true', help='drop pop and its list-relative copies from the features')
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    D, feats = build_features()
    if args.nopop:
        feats = [f for f in feats if f not in ('pop', 'pop_c', 'pop_z')]
    scaf, lib = groups_of(D)
    Dn = D[D.stratum == 'np'].copy()
    Dt = D[D.stratum == 'tims'].copy()
    mids = np.array(sorted(Dn.mid.unique()))
    rep = dict(n_features=len(feats))
    oof_all = {}
    for scheme in ('scaffold', 'library'):
        if scheme == 'scaffold':
            gk = scaf.reindex(mids).values
            ug = np.unique(gk); rng = np.random.default_rng(0); rng.shuffle(ug)
            fold_of_g = {g: i % 5 for i, g in enumerate(ug)}
            fold = np.array([fold_of_g[g] for g in gk])
            names = [f'scaf{i}' for i in range(5)]
        else:
            gk = lib.reindex(mids).values
            names = sorted(np.unique(gk))
            fold = np.array([names.index(g) for g in gk])
        fm = dict(zip(mids, fold))
        Dn['fold'] = Dn.mid.map(fm)
        Dn['model'] = np.nan
        models, per = [], {}
        for f, nm in enumerate(names):
            tr, te = Dn[Dn.fold != f], Dn[Dn.fold == f]
            if not len(te):
                continue
            b = fit(tr, feats)
            models.append(b)
            Dn.loc[te.index, 'model'] = b.predict(te[feats].values.astype(np.float32))
            T = score_table(Dn.loc[te.index])
            per[nm] = block(T)
            print(scheme, nm, json.dumps(per[nm]), flush=True)
        T = score_table(Dn)
        oof_all[scheme] = Dn[['mid', 'pid', 'model']].copy()
        # src-matched lists: rivals that are train-set structures (src 1/3), like the truth
        Dm = Dn[(Dn.is_truth == 1) | Dn.src.isin([1, 3])]
        Dm = Dm[Dm.groupby('mid').mid.transform('size') >= 2]
        rep[scheme] = dict(folds=per, pooled=block(T), src_matched=block(score_table(Dm)))
        print(scheme, 'POOLED', json.dumps(rep[scheme]['pooled']), flush=True)
        print(scheme, 'SRC-MATCHED', json.dumps(rep[scheme]['src_matched']), flush=True)
        if scheme == 'scaffold' and len(Dt):
            Dt['model'] = np.mean([b.predict(Dt[feats].values.astype(np.float32)) for b in models], axis=0)
            rep['tims_transfer'] = block(score_table(Dt))
            print('TIMS', json.dumps(rep['tims_transfer']), flush=True)
            imp = pd.Series(np.mean([b.feature_importance('gain') for b in models], 0), index=feats).sort_values(ascending=False)
            rep['top_features'] = {k: round(float(v), 1) for k, v in imp.head(25).items()}
    pd.concat([v.assign(scheme=k) for k, v in oof_all.items()]).to_parquet(f'{OUT}/step2_oof{args.tag}.parquet')
    json.dump(rep, open(f'{OUT}/step2_report{args.tag}.json', 'w'), indent=1)
    print('top features', rep.get('top_features'))


if __name__ == '__main__':
    main()
