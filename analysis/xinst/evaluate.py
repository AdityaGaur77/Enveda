"""Cross-instrument study, step 3: baseline + transfer methods, same-mass library matching.

Per pair (timsTOF query spectrum, index spectrum): greedy cosine (several intensity / m/z transforms), entropy
similarity (Li 2021), matched peaks.  Per (unit, candidate structure): best pair etc.
Methods (all tuned / learned on TRAIN units, chosen on DEV, reported on TEST):
  base_cos   sqrt intensity cosine (tol 0.01 Da), best pair with >= 3 matched peaks
  base_ent   entropy similarity, same pairs
  (modified cosine == cosine inside a 10 ppm window, so not repeated here)
  pow        best of it^b * mz^a (b .25/.5/1, a 0/.5/1) x precursor-region drop
  rel        peak reliability weights (m/z ratio x rel. intensity x neutral-loss band, per side timsTOF / other),
             learned from train true pairs: p(match|true) or p(match|true)/p(match|best decoy)
  ce         energy-aware: cos + lam * (gt[qCE bin, refCE bin] - max_ref gt), gt = mean true-pair cos (train)
  lgbm       LightGBM binary on (unit, structure) features of all the above
Gate: promote top-1 when its best pair with >= 6 matched peaks has score >= t.  Condition A = truth's other-
instrument spectra present; condition B = truth's spectra all removed (any pass = false promotion).
Out: work/xinst/report_lib.json, work/xinst/ukscores.parquet

py -3.11 -I -X utf8 analysis/xinst/evaluate.py
"""
import json
import time

import numpy as np
import pandas as pd

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import simlib as S  # noqa: E402

R = 'C:/Users/adity/Downloads/Enveda'
W = f'{R}/work/xinst'
RNG = np.random.default_rng(11)
NB = 2000


def boot(a, b=None, n=NB):
    a = np.asarray(a, float)
    d = a if b is None else a - np.asarray(b, float)
    ix = RNG.integers(0, len(d), (n, len(d)))
    m = d[ix].mean(1)
    return [round(float(d.mean()), 4), round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def main():
    t0 = time.time()
    Z = np.load(f'{W}/sub.npz'); P = np.load(f'{W}/pairs.npz')
    off, mz, it, prec = Z['off'], Z['mz'], Z['it'].astype(np.float32), Z['prec']
    instr, skid, sce, sunit = Z['instr'], Z['kid'], Z['ce'], Z['unit']
    side = (instr != 0).astype(np.int64)
    U = pd.read_parquet(f'{W}/units.parquet'); Q = pd.read_parquet(f'{W}/qspec.parquet')
    pu, pq, pc = P['u'], P['q'].astype(np.int64), P['c'].astype(np.int64)
    SUF = ''
    if '--notims' in sys.argv:  # index without ANY timsTOF spectrum (pure cross-instrument; removes the
        keep = instr[pc] != 0   # 'candidate has timsTOF refs -> not the truth' selection artefact)
        pu, pq, pc = pu[keep], pq[keep], pc[keep]; SUF = '_notims'
    ukid = U.set_index('uid').kid.reindex(np.arange(U.uid.max() + 1)).values
    usplit = U.set_index('uid').split.reindex(np.arange(U.uid.max() + 1)).values
    unp = U.set_index('uid').np.reindex(np.arange(U.uid.max() + 1)).values
    ck = skid[pc]
    truth = ck == ukid[pu]
    print('pairs', len(pu), 'true pairs', truth.sum(), flush=True)
    e = S.ent_weights(off, it)
    dummy = np.ones((2, S.NBIN), np.float64)

    def run(b=0.5, a=0.0, noprec=False, mult=None):
        w = S.make_weights(off, mz, it, prec, side, b, a, noprec, mult if mult is not None else dummy, mult is not None)
        c, en, nm = S.score_pairs(pq, pc, off, mz, w, e, S.TOL, prec, False)
        return c, en, nm, w

    cos0, ent0, nm0, w0 = run()
    print('base scored', round(time.time() - t0), flush=True)
    # (unit, key) groups
    gid, gk = pd.factorize(pd.Series(pu.astype(np.int64) * 10 ** 7 + ck))
    G = pd.DataFrame({'uid': (gk.values // 10 ** 7).astype(int), 'kid': (gk.values % 10 ** 7).astype(int)})
    G['truth'] = G.kid.values == ukid[G.uid.values]
    G['split'] = usplit[G.uid.values]; G['np'] = unp[G.uid.values]
    ng = len(G)

    def gmax(v, mask=None):
        out = np.zeros(ng, np.float32)
        vv = np.where(mask, v, 0).astype(np.float32) if mask is not None else v.astype(np.float32)
        np.maximum.at(out, gid, vv)
        return out

    def unit_metrics(score, Gf=None):
        """per unit: RR and top1 of the truth among window structures (ties split)."""
        Gf = G if Gf is None else Gf
        d = pd.DataFrame({'uid': Gf.uid.values, 's': score, 't': Gf.truth.values})
        ts = d[d.t].set_index('uid').s
        d['ts'] = ts.reindex(d.uid).values
        d['gt'] = d.s > d.ts; d['eq'] = (d.s == d.ts) & ~d.t
        a = d.groupby('uid').agg(g=('gt', 'sum'), q=('eq', 'sum'))
        a['rank'] = 1 + a.g + a.q / 2.0
        a['rr'] = 1.0 / a['rank']
        a['top1'] = ((a.g == 0) & (a.q == 0)).astype(float) + ((a.g == 0) & (a.q > 0)) / (1 + a.q)
        a = a.reindex(U.uid.values).fillna({'rr': 0.0, 'top1': 0.0})
        return a.rr.values, a.top1.values

    sel = {s: (U.split == s).values for s in ['train', 'dev', 'test']}
    npm = U.np.values
    res = {'n_units': {s: int(v.sum()) for s, v in sel.items()}, 'n_np_test': int((sel['test'] & npm).sum())}
    in_win = G[G.truth].uid.unique()
    res['truth_in_window'] = {s: float(np.isin(U.uid.values[v], in_win).mean()) for s, v in sel.items()}
    res['window_structs_median'] = float(G.groupby('uid').size().median())

    def summ(name, score):
        rr, t1 = unit_metrics(score)
        out = {}
        for s in ['dev', 'test']:
            out[s] = {'mrr': round(float(rr[sel[s]].mean()), 4), 'top1': round(float(t1[sel[s]].mean()), 4)}
        out['test_np'] = {'mrr': round(float(rr[sel['test'] & npm].mean()), 4),
                          'top1': round(float(t1[sel['test'] & npm].mean()), 4)}
        print(name, out, flush=True)
        return rr, t1, out

    ok3 = nm0 >= 3
    S_cos = gmax(cos0, ok3); S_ent = gmax(ent0, ok3)
    base = {}
    base['cos'] = summ('base_cos', S_cos)
    base['ent'] = summ('base_ent', S_ent)
    res['base'] = {k: v[2] for k, v in base.items()}

    # ---------------- power / m/z transform grid
    grid = {}
    cache = {}
    for b in [0.25, 0.5, 1.0]:
        for a in [0.0, 0.5, 1.0]:
            for npre in [False, True]:
                c, _, nm, _ = run(b, a, npre)
                sc = gmax(c, nm >= 3)
                rr, t1 = unit_metrics(sc)
                grid[f'b{b}_a{a}_np{int(npre)}'] = {'dev_mrr': round(float(rr[sel['dev']].mean()), 4),
                                                    'train_mrr': round(float(rr[sel['train']].mean()), 4)}
                cache[(b, a, npre)] = (c, nm)
    res['pow_grid'] = grid
    best = max(cache, key=lambda k: grid[f'b{k[0]}_a{k[1]}_np{int(k[2])}']['train_mrr'] + grid[f'b{k[0]}_a{k[1]}_np{int(k[2])}']['dev_mrr'])
    res['pow_best'] = str(best)
    cosP, nmP = cache[best]
    S_pow = gmax(cosP, nmP >= 3)
    base['pow'] = summ('pow', S_pow)
    print('grid done', round(time.time() - t0), flush=True)

    # ---------------- reliability weights (learned on train true / hardest-decoy pairs, base weights)
    tr_u = sel['train'][pu] if False else np.isin(pu, U.uid.values[sel['train']])
    df = pd.DataFrame({'u': pu, 'q': pq, 'c': pc, 'cos': cos0, 't': truth})
    dtr = df[tr_u & ok3]
    tp = dtr[dtr.t].sort_values('cos', ascending=False).drop_duplicates('q')
    dp = dtr[~dtr.t].sort_values('cos', ascending=False).drop_duplicates('q')
    cnt_t = np.zeros((2, S.NBIN)); hit_t = np.zeros((2, S.NBIN)); cnt_d = np.zeros((2, S.NBIN)); hit_d = np.zeros((2, S.NBIN))
    S.bin_counts(tp.q.values, tp.c.values, off, mz, it, prec, w0, S.TOL, side, cnt_t, hit_t)
    S.bin_counts(dp.q.values, dp.c.values, off, mz, it, prec, w0, S.TOL, side, cnt_d, hit_d)
    prior_t = hit_t.sum(1, keepdims=True) / cnt_t.sum(1, keepdims=True)
    prior_d = hit_d.sum(1, keepdims=True) / cnt_d.sum(1, keepdims=True)
    pt = (hit_t + 20 * prior_t) / (cnt_t + 20); pd_ = (hit_d + 20 * prior_d) / (cnt_d + 20)
    rel_true = pt / pt.mean(1, keepdims=True)
    rel_lr = np.clip(pt / pd_, 0.2, 5.0); rel_lr = rel_lr / rel_lr.mean(1, keepdims=True)
    res['rel_match_rate'] = {'tims_true': float(prior_t[0, 0]), 'other_true': float(prior_t[1, 0]),
                             'tims_decoy': float(prior_d[0, 0]), 'other_decoy': float(prior_d[1, 0])}
    relres = {}
    rel_cache = {}
    for nmw, mult in [('true', rel_true), ('lr', rel_lr), ('sqrt_lr', np.sqrt(rel_lr))]:
        for (b, a, npre) in [(0.5, 0.0, False), best]:
            c, _, nm, _ = run(b, a, npre, mult)
            sc = gmax(c, nm >= 3)
            rr, _ = unit_metrics(sc)
            k = f'{nmw}_b{b}_a{a}_np{int(npre)}'
            relres[k] = {'train_mrr': round(float(rr[sel['train']].mean()), 4), 'dev_mrr': round(float(rr[sel['dev']].mean()), 4)}
            rel_cache[k] = (c, nm)
    res['rel_grid'] = relres
    kb = max(relres, key=lambda k: relres[k]['dev_mrr'] + relres[k]['train_mrr'])
    res['rel_best'] = kb
    cosR, nmR = rel_cache[kb]
    S_rel = gmax(cosR, nmR >= 3)
    base['rel'] = summ('rel', S_rel)
    print('rel done', round(time.time() - t0), flush=True)

    # ---------------- energy-aware
    qce = sce[pq]
    qb = np.where(qce < 30, 0, np.where(qce <= 50, 1, 2))
    rce = sce[pc]; ru = sunit[pc]; rs = side[pc]
    rb = np.full(len(pc), 11)
    tims = rs == 0
    rb[tims] = np.where(rce[tims] < 30, 0, np.where(rce[tims] <= 50, 1, 2))
    ev = (rs == 1) & np.isin(ru, [0, 2]) & np.isfinite(rce)
    rb[ev] = 3 + np.digitize(rce[ev], [15, 30, 50])
    nce = (rs == 1) & (ru == 1) & np.isfinite(rce)
    rb[nce] = 7 + np.digitize(rce[nce], [25, 40, 60])
    cell = qb * 12 + rb
    trm = tr_u & ok3
    gt = np.bincount(cell[trm & truth], cos0[trm & truth], 36) / np.maximum(np.bincount(cell[trm & truth], None, 36), 1)
    nt = np.bincount(cell[trm & truth], None, 36)
    gt = np.where(nt >= 20, gt, np.nan).reshape(3, 12)
    rowmax = np.nanmax(gt, 1)
    pen = (gt - rowmax[:, None])
    pen = np.where(np.isfinite(pen), pen, np.nanmin(pen))
    res['ce_true_cos_table'] = {'rows=qCE<30,30-50,>50': np.round(np.nan_to_num(gt, nan=-1), 3).tolist(),
                                'cols': ['tims<30', 'tims30-50', 'tims>50', 'eV<15', 'eV15-30', 'eV30-50', 'eV>50',
                                         'NCE<25', 'NCE25-40', 'NCE40-60', 'NCE>=60', 'unknown']}
    pp = pen.reshape(-1)[cell]
    ceres = {}
    for lam in [0.0, 0.25, 0.5, 1.0, 2.0]:
        sc = gmax(cosP + lam * pp, nmP >= 3)
        rr, _ = unit_metrics(sc)
        ceres[lam] = {'train_mrr': round(float(rr[sel['train']].mean()), 4), 'dev_mrr': round(float(rr[sel['dev']].mean()), 4)}
    res['ce_grid'] = {str(k): v for k, v in ceres.items()}
    lam = max(ceres, key=lambda k: ceres[k]['dev_mrr'] + ceres[k]['train_mrr'])
    res['ce_lam'] = lam
    S_ce = gmax(cosP + lam * pp, nmP >= 3)
    base['ce'] = summ('ce', S_ce)

    # ---------------- features for LightGBM
    import lightgbm as lgb
    pdq = pd.DataFrame({'g': gid, 'q': pq, 'c0': cos0 * ok3, 'e0': ent0 * ok3, 'cp': cosP * (nmP >= 3)})
    aom_c = pdq.groupby(['g', 'q']).c0.max().groupby('g').mean().reindex(np.arange(ng)).values
    aom_e = pdq.groupby(['g', 'q']).e0.max().groupby('g').mean().reindex(np.arange(ng)).values
    aom_p = pdq.groupby(['g', 'q']).cp.max().groupby('g').mean().reindex(np.arange(ng)).values
    frac7 = (pdq.groupby(['g', 'q']).c0.max() >= 0.7).groupby('g').mean().reindex(np.arange(ng)).values
    # best pair attributes (by base cos)
    order = np.lexsort((-(cos0 * ok3), gid))
    first = order[np.r_[0, np.flatnonzero(np.diff(gid[order])) + 1]]
    bp = np.empty(ng, np.int64); bp[gid[first]] = first
    F = pd.DataFrame({
        'cos': S_cos, 'ent': S_ent, 'pow': S_pow, 'rel': S_rel, 'ce': S_ce,
        'cos6': gmax(cos0, nm0 >= 6), 'ent6': gmax(ent0, nm0 >= 6),
        'aom_cos': aom_c, 'aom_ent': aom_e, 'aom_pow': aom_p, 'frac7': frac7,
        'nm_best': nm0[bp].astype(float), 'nm_max': gmax(nm0.astype(np.float32)),
        'b_side': rs[bp], 'b_unit': ru[bp], 'b_rb': rb[bp], 'b_pen': pp[bp],
        'b_dce': np.where(np.isin(ru[bp], [0, 2]), np.abs(qce[bp] - rce[bp]), np.nan),
        'b_npk': np.diff(off)[pc[bp]].astype(float), 'q_npk': np.diff(off)[pq[bp]].astype(float),
    })
    gs = pd.DataFrame({'g': gid, 'c': pc, 's': rs})
    F['n_ref'] = gs.groupby('g').c.nunique().reindex(np.arange(ng)).values
    F['has_tims'] = gs.groupby('g').s.min().reindex(np.arange(ng)).values == 0
    F['has_tims'] = F.has_tims.astype(float)
    F['n_win'] = G.groupby('uid').kid.transform('size').values.astype(float)
    F['n_q'] = Q.groupby('uid').size().reindex(G.uid.values).values.astype(float)
    y = G.truth.values.astype(int)
    trg = G.split.values == 'train'; dvg = G.split.values == 'dev'
    prm = dict(objective='binary', learning_rate=0.03, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8,
               bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=3)
    dtr_ = lgb.Dataset(F[trg], y[trg]); ddv = lgb.Dataset(F[dvg], y[dvg])
    bst = lgb.train(prm, dtr_, 3000, valid_sets=[ddv], callbacks=[lgb.early_stopping(100, verbose=False)])
    S_lgb = bst.predict(F, num_iteration=bst.best_iteration).astype(np.float32)
    res['lgbm_iters'] = int(bst.best_iteration)
    res['lgbm_importance'] = dict(sorted(zip(F.columns, bst.feature_importance('gain').round(0).tolist()),
                                         key=lambda x: -x[1])[:10])
    base['lgbm'] = summ('lgbm', S_lgb)
    # train-only-free variant: lgbm without base-score features? (not needed)

    # ---------------- paired bootstrap on test vs base_cos and base_ent
    T = sel['test']; TN = sel['test'] & npm
    cmp = {}
    for m in ['ent', 'pow', 'rel', 'ce', 'lgbm']:
        cmp[m] = {}
        for ref in ['cos', 'ent']:
            if m == ref:
                continue
            cmp[m][f'vs_{ref}'] = {
                'mrr_test': boot(base[m][0][T], base[ref][0][T]), 'top1_test': boot(base[m][1][T], base[ref][1][T]),
                'mrr_np': boot(base[m][0][TN], base[ref][0][TN]), 'top1_np': boot(base[m][1][TN], base[ref][1][TN])}
    res['paired_test'] = cmp
    res['ci_abs'] = {m: {'mrr_test': boot(base[m][0][T]), 'top1_test': boot(base[m][1][T]),
                         'mrr_np': boot(base[m][0][TN]), 'top1_np': boot(base[m][1][TN])} for m in base}

    # ---------------- gates: condition A (truth refs present) and B (truth removed)
    gscore = {'cos': gmax(cos0, nm0 >= 6), 'ent': gmax(ent0, nm0 >= 6), 'pow': gmax(cosP, nmP >= 6),
              'rel': gmax(cosR, nmR >= 6), 'ce': gmax(cosP + lam * pp, nmP >= 6),
              'lgbm': np.where(gmax(nm0.astype(np.float32)) >= 6, S_lgb, 0).astype(np.float32)}

    def top_per_unit(s, drop_truth):
        d = pd.DataFrame({'uid': G.uid.values, 's': s, 't': G.truth.values})
        if drop_truth:
            d = d[~d.t]
        d = d.sort_values('s', ascending=False).drop_duplicates('uid').set_index('uid').reindex(U.uid.values)
        return d.s.fillna(0).values, d.t.astype(float).fillna(0).values.astype(bool)

    gates = {}
    for m, s in gscore.items():
        sa, ta = top_per_unit(s, False); sb, _ = top_per_unit(s, True)
        gates[m] = (sa, ta, sb)
    gres = {}
    for m in ['cos', 'ent']:
        for t in [0.85, 0.87, 0.90]:
            sa, ta, sb = gates[m]
            row = {}
            for nm_, msk in [('test', T), ('test_np', TN), ('dev', sel['dev'])]:
                pa = sa[msk] >= t
                row[nm_] = {'pass_A': round(float(pa.mean()), 4), 'true_promo_A': round(float((pa & ta[msk]).mean()), 4),
                            'false_promo_A': round(float((pa & ~ta[msk]).mean()), 4),
                            'precision_A': round(float((pa & ta[msk]).sum() / max(pa.sum(), 1)), 4),
                            'false_pass_B': round(float((sb[msk] >= t).mean()), 4)}
            gres[f'{m}_{t}_n6'] = row
    res['gates_fixed'] = gres
    # matched-risk comparison: threshold per method so that DEV false_pass_B equals base ent 0.87 / cos 0.87
    mr = {}
    for refm, reft in [('ent', 0.87), ('cos', 0.87)]:
        target = float((gates[refm][2][sel['dev']] >= reft).mean())
        mr_ref = {}
        for m, (sa, ta, sb) in gates.items():
            cand = np.unique(np.round(sb[sel['dev']], 4))
            fr = np.array([(sb[sel['dev']] >= x).mean() for x in cand])
            okc = cand[fr <= target]
            thr = float(okc.min()) if len(okc) else 1.01
            ptA = (sa >= thr) & ta; fpA = (sa >= thr) & ~ta; fpB = sb >= thr
            mr_ref[m] = {'thr': round(thr, 4), 'true_promo_A_test': boot(ptA[T]), 'false_promo_A_test': boot(fpA[T]),
                         'false_pass_B_test': boot(fpB[T]), 'true_promo_A_np': boot(ptA[TN]), 'false_pass_B_np': boot(fpB[TN]),
                         'true_promo_vs_ref_test': None}
            mr_ref[m]['_ptA'] = ptA
        for m in mr_ref:
            mr_ref[m]['true_promo_vs_ref_test'] = boot(mr_ref[m]['_ptA'][T], mr_ref[refm]['_ptA'][T])
            mr_ref[m]['true_promo_vs_ref_np'] = boot(mr_ref[m]['_ptA'][TN], mr_ref[refm]['_ptA'][TN])
        for m in mr_ref:
            del mr_ref[m]['_ptA']
        mr[f'matched_to_{refm}_{reft}'] = {'dev_false_pass_B': round(target, 4), 'methods': mr_ref}
    res['gates_matched_risk'] = mr
    # save per-unit scores for later
    out = G[['uid', 'kid', 'truth', 'split', 'np']].copy()
    for k, v in [('cos', S_cos), ('ent', S_ent), ('pow', S_pow), ('rel', S_rel), ('ce', S_ce), ('lgbm', S_lgb)]:
        out[k] = v
    out.to_parquet(f'{W}/ukscores{SUF}.parquet', index=False)
    np.save(f'{W}/rel_mult{SUF}.npy', {'true': rel_true, 'lr': rel_lr}[kb.split('_')[0]] if not kb.startswith('sqrt') else np.sqrt(rel_lr))
    json.dump({'pen_table': pen.tolist(), 'pow_best': list(best), 'rel_best': kb, 'ce_lam': lam},
              open(f'{W}/learned{SUF}.json', 'w'))
    json.dump(res, open(f'{W}/report_lib{SUF}.json', 'w'), indent=1, default=str)
    print('done', round(time.time() - t0))


if __name__ == '__main__':
    main()
