"""Complementarity of the CASMI26 lines on leak-free offline benches (v2).

Arm A = the 0.514-style list: the kz fusion cell's exact arithmetic
        gl_fuse.rerank_multi(smis, None, 1/(i+1), formulas, [metfrag, glacier], [0.5, 0.5], min_covered=2)
        on the popularity-ordered candidate list.
Arm B = the 0.487-line proxy: LightGBM LambdaRank over per-candidate features, LEAVE-ONE-LIBRARY-OUT
        (analysis/isobench/ltr_bench.py, 'ltr all features').

Panel 1  work/isobench/bench.json (1,475 molecules, 6 libraries, 31 cands, popularity-ordered)
         ALL / CLEAN (truth not in MassSpecGym at all) / NOT_TRAIN
         + a ladder: pop base, kz fusion, hand z-blend, LGBM
Panel 2  work/r1bench/bench_mix.json (3,000 timsTOF holdout molecules, truth + 30 rivals)
         engine-vs-engine: GLACIER stock (the 0.514 line's forward model) vs the sanpier neural
         `best_validation_model` (the 0.480 line's engine). The candidate order on this bench is
         truth-first by construction, so the 0.514 *rank prior* cannot be replayed here.

Run: python analysis/deepseek/blend_bench.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
sys.path.insert(0, str(ROOT / 'analysis' / 'isobench'))
sys.path.insert(0, str(ROOT / 'ext' / 'ahmedberatozer__casmi26-glacier'))
import gl_fuse                      # noqa: E402
import eval_bench as E              # noqa: E402
import ltr_bench as L               # noqa: E402

ISO = ROOT / 'work' / 'isobench'
R1 = ROOT / 'work' / 'r1bench'
OUT = ROOT / 'analysis' / 'deepseek' / 'work' / 'blend_bench.json'
MSG = ROOT / 'ext' / 'massspecgym' / 'MassSpecGym.tsv'


# ------------------------------------------------------------------ helpers
def mrr_of_orders(orders, truths):
    tot = 0.0
    for o, t in zip(orders, truths):
        pos = list(o).index(t) if t in o else None
        tot += 1.0 / (pos + 1) if pos is not None else 0.0
    return tot / len(orders)


def top1_of_orders(orders, truths):
    return float(np.mean([int(list(o)[0] == t) for o, t in zip(orders, truths)]))


def rrf(rank_lists, k=60.0):
    n = len(rank_lists[0])
    v = np.zeros(n)
    for order in rank_lists:
        for r, i in enumerate(order):
            v[i] += 1.0 / (k + r + 1.0)
    return v


def boot_ci(d, n=10000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    bs = rng.choice(d, (n, len(d))).mean(1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def msg_folds():
    df = pd.read_csv(MSG, sep='\t', usecols=['inchikey', 'fold'], low_memory=False)
    keys = df.inchikey.astype(str).str[:14]
    return set(keys) - {'nan'}, set(keys[df.fold == 'train']) - {'nan'}


# ------------------------------------------------------------------ panel 1
def panel_isobench():
    mols = json.loads((ISO / 'bench.json').read_text(encoding='utf-8'))
    S = E.load_scores()
    df = L.prepare(L.build_features(mols, S, 7))

    import lightgbm as lgb
    feats = ['z_' + c for c in L.ZCOLS] + ['has_glacier', 'rank_pop', 'rank_glacier',
                                           'nl_match', 'nl_contra', 'nl_match_rel', 'nl_contra_rel']
    libs = sorted(df.lib.unique())
    pred = pd.Series(np.nan, index=df.index)
    for lib in libs:
        tr, te = df[df.lib != lib], df[df.lib == lib]
        tr = tr.sort_values('mid', kind='stable')
        grp = tr.groupby('mid', sort=False).size().values
        mdl = lgb.LGBMRanker(objective='lambdarank', n_estimators=300, learning_rate=0.03, num_leaves=15,
                             min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                             reg_lambda=1.0, random_state=0, verbose=-1)
        mdl.fit(tr[feats], tr.truth, group=grp)
        pred.loc[te.index] = mdl.predict(te[feats])
    df = df.assign(_b=pred.values)

    by_mid = {m['mid']: m for m in mols}
    rows = []
    for mid, g in df.groupby('mid', sort=False):
        m = by_mid[mid]
        cands = m['cands']
        smis = [c['smiles'] for c in cands]
        n = len(smis)
        fms = [m['formula']] * n
        base = [1.0 / (i + 1) for i in range(n)]
        mf = S['metfrag'].get(mid) or {}
        gl = S['glacier'].get(mid) or {}
        oA = gl_fuse.rerank_multi(smis, None, base, fms, [mf, gl], [0.5, 0.5], top_n=n, min_covered=2)

        pop = np.array([c['pop'] for c in cands], float)
        mv = np.array([np.nan if mf.get(s) is None else mf[s] for s in smis], float)
        gv = np.array([np.nan if gl.get(s) is None else gl[s] for s in smis], float)
        # hand fusion on global z (ltr_bench's baseline), and the pop-only list
        hand = E.z(np.nan_to_num(pop, nan=np.nanmin(pop))) + 1.5 * E.z(gv) + 0.5 * E.z(mv)
        o_hand = list(np.argsort(-hand, kind='stable'))
        o_pop = list(np.argsort(-np.nan_to_num(pop, nan=-1e9), kind='stable'))

        ps = g.set_index('smiles')._b
        sB = np.nan_to_num(np.array([ps.get(s, np.nan) for s in smis], float), nan=-1e9)
        oB = list(np.argsort(-sB, kind='stable'))
        t = next(i for i, c in enumerate(cands) if c['truth'])
        rows.append(dict(mid=mid, key=m['key'], n=n, t=t, oA=oA, oB=oB, o_hand=o_hand, o_pop=o_pop,
                         sA=np.array(base, float), sB=sB, s_hand=hand))
    return rows


# ------------------------------------------------------------------ panel 2
def panel_r1():
    bench = json.loads((R1 / 'bench_mix.json').read_text(encoding='utf-8'))
    nn = json.loads((R1 / 'scores_neural_best_validation_model_mix.json').read_text(encoding='utf-8'))
    gl = json.loads((R1 / 'scores_glacier_stock_bench_mix.json').read_text(encoding='utf-8'))
    rows = []
    for m in bench:
        s = nn.get(m['mid'])
        if not s:
            continue
        cs = [c for c in m['cands'] if c['key'] in s]
        if len(cs) < 2 or not any(c['truth'] for c in cs):
            continue
        gm = gl.get(m['mid']) or {}
        if not gm:
            continue
        gv = np.array([gm.get(c['smiles'], np.nan) for c in cs], float)
        gv = np.nan_to_num(gv, nan=np.nanmin(gv) if np.isfinite(gv).any() else 0.0)
        nv = np.array([s[c['key']][2] for c in cs], float)
        t = next(i for i, c in enumerate(cs) if c['truth'])
        rows.append(dict(mid=m['mid'], key=m['key'], n=len(cs), t=t,
                         oA=list(np.argsort(-gv, kind='stable')), oB=list(np.argsort(-nv, kind='stable')),
                         sA=gv, sB=nv))
    return rows


# ------------------------------------------------------------------ report
def report(name, rows):
    t = [r['t'] for r in rows]
    n = len(rows)
    a1 = np.array([int(r['oA'][0] == r['t']) for r in rows], float)
    b1 = np.array([int(r['oB'][0] == r['t']) for r in rows], float)
    union = float(np.mean(np.maximum(a1, b1)))
    mrr_a = mrr_of_orders([r['oA'] for r in rows], t)
    mrr_b = mrr_of_orders([r['oB'] for r in rows], t)

    o_rrf = [list(np.argsort(-rrf([r['oA'], r['oB']], 60.0), kind='stable')) for r in rows]
    o_rrf20 = [list(np.argsort(-rrf([r['oA'], r['oB']], 20.0), kind='stable')) for r in rows]
    grid, o_z = {}, {}
    for w in (0.25, 0.5, 1.0, 2.0):
        o = []
        for r in rows:
            s = E.z(r['sA']) + w * E.z(r['sB'])
            o.append(list(np.argsort(-s, kind='stable')))
        o_z[w] = o
        grid[w] = (top1_of_orders(o, t), mrr_of_orders(o, t))

    def fb(o):
        r1 = np.array([int(list(x)[0] == r['t']) for x, r in zip(o, rows)], float)
        best = np.maximum(a1, b1)
        return dict(fixed=int(np.sum((r1 == 1) & (best == 0))), broken=int(np.sum((r1 == 0) & (best == 1))),
                    same=int(np.sum(r1 == best)))

    out = dict(panel=name, n=n, armA_top1=float(a1.mean()), armB_top1=float(b1.mean()),
               armA_mrr=mrr_a, armB_mrr=mrr_b,
               A_wrong_B_right=int(np.sum((a1 == 0) & (b1 == 1))),
               A_right_B_wrong=int(np.sum((a1 == 1) & (b1 == 0))),
               both_right=int(np.sum((a1 == 1) & (b1 == 1))), both_wrong=int(np.sum((a1 == 0) & (b1 == 0))),
               oracle_union_top1=union, oracle_gain_vs_A=union - float(a1.mean()),
               oracle_gain_vs_best=union - max(float(a1.mean()), float(b1.mean())),
               rrf60_top1=top1_of_orders(o_rrf, t), rrf60_mrr=mrr_of_orders(o_rrf, t),
               rrf20_top1=top1_of_orders(o_rrf20, t),
               zblend={str(w): dict(top1=v[0], mrr=v[1]) for w, v in grid.items()},
               fb_rrf60=fb(o_rrf), fb_zblend={str(w): fb(o) for w, o in o_z.items()})

    d_mrr = np.array([(1.0 / (list(r['oB']).index(r['t']) + 1)) - (1.0 / (list(r['oA']).index(r['t']) + 1))
                      for r in rows])
    d_r1 = b1 - a1
    out['dMRR_B_minus_A'] = float(d_mrr.mean())
    out['dMRR_ci'] = boot_ci(d_mrr)
    out['drank1_B_minus_A'] = float(d_r1.mean())
    out['drank1_ci'] = boot_ci(d_r1)
    out['doracle_ci'] = boot_ci(np.maximum(a1, b1) - a1)

    print(f'\n=== {name}  n={n}')
    print(f'  arm A top-1 {out["armA_top1"]:.4f}  MRR {mrr_a:.4f}')
    print(f'  arm B top-1 {out["armB_top1"]:.4f}  MRR {mrr_b:.4f}')
    print(f'  A wrong & B right {out["A_wrong_B_right"]:5d}   A right & B wrong {out["A_right_B_wrong"]:5d}   '
          f'both right {out["both_right"]:5d}  both wrong {out["both_wrong"]:5d}')
    print(f'  ORACLE union top-1 {union:.4f}  (vs A {union - a1.mean():+.4f}, vs best {out["oracle_gain_vs_best"]:+.4f})')
    print(f'  RRF k=60 top-1 {out["rrf60_top1"]:.4f} MRR {out["rrf60_mrr"]:.4f} | RRF k=20 top-1 {out["rrf20_top1"]:.4f}')
    for w, v in grid.items():
        print(f'  z(A) + {w:4.2f} z(B)  top-1 {v[0]:.4f}  MRR {v[1]:.4f}  fix/break vs best '
              f'{out["fb_zblend"][str(w)]["fixed"]}/{out["fb_zblend"][str(w)]["broken"]}')
    print(f'  RRF k=60 fix/break vs best {out["fb_rrf60"]["fixed"]}/{out["fb_rrf60"]["broken"]}')
    print(f'  dMRR B-A {d_mrr.mean():+.4f}  95% [{out["dMRR_ci"][0]:+.4f}, {out["dMRR_ci"][1]:+.4f}]')
    print(f'  drank1 B-A {d_r1.mean():+.4f}  95% [{out["drank1_ci"][0]:+.4f}, {out["drank1_ci"][1]:+.4f}]')
    print(f'  doracle  {np.mean(np.maximum(a1, b1) - a1):+.4f}  95% [{out["doracle_ci"][0]:+.4f}, {out["doracle_ci"][1]:+.4f}]')
    return out


def ladder(name, rows):
    t = [r['t'] for r in rows]
    print(f'\n--- ladder {name} (n={len(rows)})')
    for k in ('o_pop', 'oA', 'o_hand', 'oB'):
        if k in rows[0]:
            print(f'  {k:8s} top-1 {top1_of_orders([r[k] for r in rows], t):.4f}  MRR {mrr_of_orders([r[k] for r in rows], t):.4f}')


def main():
    msg_all, msg_train = msg_folds()
    res = {}

    rows = panel_isobench()
    ladder('isobench ALL', rows)
    res['isobench_ALL'] = report('isobench ALL (6 libraries, popularity-ordered lists)', rows)
    clean = [r for r in rows if r['key'] not in msg_all]
    ladder('isobench CLEAN', clean)
    res['isobench_CLEAN'] = report('isobench CLEAN (truth not in MassSpecGym at all)', clean)
    nottrain = [r for r in rows if r['key'] not in msg_train]
    ladder('isobench NOT_TRAIN', nottrain)
    res['isobench_NOT_TRAIN'] = report('isobench NOT_TRAIN (truth not in MassSpecGym train)', nottrain)

    r1 = panel_r1()
    res['r1bench_ALL'] = report('r1bench timsTOF holdout (GLACIER stock vs neural best_validation)', r1)
    print(f'  [all {len(r1)} r1bench truths are outside MassSpecGym: '
          f'{sum(1 for r in r1 if r["key"] not in msg_all)}/{len(r1)})')

    OUT.write_text(json.dumps(res, indent=1), encoding='utf-8')
    print(f'\nwrote {OUT}')


if __name__ == '__main__':
    main()
