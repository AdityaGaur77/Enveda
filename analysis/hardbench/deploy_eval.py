"""Like-for-like swap test for RR8: a model that sees ONLY what the RR8 overlay sees (spectra + candidate SMILES),
scored through the SAME deployed rail on the production-like order z(nn_ens) + 0.5 z(pop):
  leader-formula group re-ordered by z(-log position) + alpha * z(score), alpha = 1 (RR8_ALPHA).

Features: the vendor RR8 feature set (49 + MetFrag-lite default/baseline) aggregated over spectra as mean / max / min
plus positive/negative-mode means, raw + list-centred + list-z. No nn, no pop, no mass/tani (not in the overlay).
CV: scaffold GroupKFold(5) and leave-one-library-out on stratum np; tims scored by the scaffold-fold models.

python analysis/hardbench/deploy_eval.py
"""
import json

import numpy as np
import pandas as pd

import eval_baseline as eb
import train_rank as tr

OUT = tr.OUT


def base_name(f):
    for suf in ('_c', '_z'):
        if f.endswith(suf):
            f = f[:-len(suf)]
    return f


def table(D, alpha=1.0):
    rows = []
    for mid, g in D.groupby('mid', sort=False):
        y = g.is_truth.values
        base = eb.z(g.nn_ens.values) + 0.5 * eb.z(g['pop'].values)
        r = dict(mid=mid, base=eb.truth_rank(base, y), rr8=eb.truth_rank(eb.fused_rr8(g, base, alpha), y))
        g2 = g.assign(rr8=g.model.values)                      # same rail, our score in place of RR8's
        r['ours'] = eb.truth_rank(eb.fused_rr8(g2, base, alpha), y)
        r['ours_a2'] = eb.truth_rank(eb.fused_rr8(g2, base, 2.0), y)
        r['rr8_a2'] = eb.truth_rank(eb.fused_rr8(g, base, 2.0), y)
        rows.append(r)
    return pd.DataFrame(rows).set_index('mid')


def blk(T):
    o = dict(n=int(len(T)))
    for c in T.columns:
        o[c] = dict(MRR=round(float(tr.rr(T[c]).mean()), 4), top1=round(float((T[c] == 1).mean()), 4))
    o['ours_vs_base'] = tr.paired(T, 'ours', 'base')
    o['ours_vs_rr8'] = tr.paired(T, 'ours', 'rr8')
    o['rr8_vs_base'] = tr.paired(T, 'rr8', 'base')
    o['ours_a2_vs_rr8_a2'] = tr.paired(T, 'ours_a2', 'rr8_a2')
    return o


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--feats', default='frag', choices=['frag', 'nn_frag'], help='frag: overlay-visible only; '
                    'nn_frag: + both neural scores (needs the pipeline neural scores at overlay time), still no pop')
    ap.add_argument('--schemes', default='scaffold,library')
    args = ap.parse_args()
    D, feats = tr.build_features()
    keep_nn = {'nn', 'nn_cos', 'nn_fp', 'nn_ctrl', 'nn_ctrl_cos', 'nn_ctrl_fp', 'nn_ens', 'nn_smax', 'nn_cos_smax',
               'nn_fp_smax', 'nn_ctrl_smax', 'nn_ctrl_cos_smax', 'nn_ctrl_fp_smax', 'nn_pos', 'nn_neg', 'nn_ctrl_pos',
               'nn_ctrl_neg', 'pop', 'formula_lead', 'formula_share', 'mass_ppm', 'tani_leader'}
    if args.feats == 'nn_frag':
        keep_nn = {'pop', 'formula_lead', 'formula_share', 'mass_ppm', 'tani_leader'}
    feats = [f for f in feats if base_name(f) not in keep_nn]
    scaf, lib = tr.groups_of(D)
    Dn = D[D.stratum == 'np'].copy(); Dt = D[D.stratum == 'tims'].copy()
    mids = np.array(sorted(Dn.mid.unique()))
    rep = dict(n_features=len(feats))
    for scheme in args.schemes.split(','):
        if scheme == 'scaffold':
            gk = scaf.reindex(mids).values
            ug = np.unique(gk); rng = np.random.default_rng(0); rng.shuffle(ug)
            fg = {g: i % 5 for i, g in enumerate(ug)}
            fold = np.array([fg[g] for g in gk]); names = [f'scaf{i}' for i in range(5)]
        else:
            gk = lib.reindex(mids).values
            names = sorted(np.unique(gk)); fold = np.array([names.index(g) for g in gk])
        Dn['fold'] = Dn.mid.map(dict(zip(mids, fold))); Dn['model'] = np.nan
        models, per = [], {}
        for f, nm in enumerate(names):
            te = Dn.fold == f
            b = tr.fit(Dn[~te], feats); models.append(b)
            Dn.loc[te, 'model'] = b.predict(Dn.loc[te, feats].values.astype(np.float32))
            per[nm] = blk(table(Dn[te]))
            x = per[nm]
            print(f'{scheme} {nm:12s} n {x["n"]:4d} base {x["base"]["MRR"]:.4f} rr8 {x["rr8"]["MRR"]:.4f} ours {x["ours"]["MRR"]:.4f} '
                  f'| ours-rr8 {x["ours_vs_rr8"]["dMRR"]} {x["ours_vs_rr8"]["dMRR_ci"]} top1 {x["ours_vs_rr8"]["dtop1"]}', flush=True)
        T = table(Dn)
        rep[scheme] = dict(folds=per, pooled=blk(T))
        print(scheme, 'POOLED', json.dumps(rep[scheme]['pooled']), flush=True)
        if scheme == 'scaffold':
            Dt['model'] = np.mean([b.predict(Dt[feats].values.astype(np.float32)) for b in models], axis=0)
            rep['tims'] = blk(table(Dt))
            print('TIMS', json.dumps(rep['tims']), flush=True)
    json.dump(rep, open(f'{OUT}/deploy_eval_report' + ('' if args.feats == 'frag' else '_' + args.feats) + '.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
