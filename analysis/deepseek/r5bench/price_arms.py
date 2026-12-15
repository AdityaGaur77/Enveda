"""R5_SWAPBENCH stage 3: price swap arms vs the shipped rule + random-jitter control.

Shipped rule (p531s cell_41 arm a): ICE-blind lists, 4/4 neural agreement, cap 15, lib guard 0.825.
Arms: cap 25/40/all; 3-of-4; guard off; covered-list variants (deployed arm-b analog fused>0;
GL+4 unanimity = bench proxy for the 6/6 KEEP1-unlock arm).
CONTROL (project rule): every arm must beat a >=100-draw random-jitter control on the same grid,
fit-selected (best fit-half dMRR inside the arm's family), reported as jitter median + p90 of test dMRR.
dMRR denominator = all 1,016 bench molecules (the board denominator is fixed, so arm-vs-arm and the
one-flip ~ +0.00049 intuition stay comparable). Bootstrap: paired molecule-level, 10k, rng(0).
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OUT = os.path.dirname(os.path.abspath(__file__))
N_BENCH = 1016
GUARD = 0.825


def build_universe(pairs, mols):
    """Per molecule: top25, raw matrix, gl raws, half, and per-challenger dRR/outcome from the REAL table."""
    uni = {}
    for r in mols.itertuples(index=False):
        uni[r.mid] = dict(smis=json.loads(r.top25), raws=json.loads(r.raws4), gl=json.loads(r.gl_raw),
                          has_gl=bool(r.has_gl), lib_max=float(r.lib_max), half=r.half, drr={}, out={})
    for r in pairs.itertuples(index=False):
        u = uni.get(r.mid)
        if u is None:
            continue
        if r.chal_is_truth:
            dRR, out = 1.0 - 1.0 / r.rank, 'W'
        elif r.leader_is_truth:
            dRR, out = 0.5 - 1.0, 'L'
        else:
            dRR, out = 0.0, 'N'
        u['drr'][r.smiles] = dRR
        u['out'][r.smiles] = out
    return uni


def fires_from_pairs(pairs_df, uni, cfg):
    """cfg = (pop, agree, cap, guard). Returns {mid: (smiles, margin)} using REAL truth flags downstream."""
    pop, agree, cap, guard = cfg
    if pop == 'blind':
        mids = {m for m, u in uni.items() if not u['has_gl'] and (not guard or u['lib_max'] < GUARD)}
    else:
        mids = {m for m, u in uni.items() if u['has_gl'] and (not guard or u['lib_max'] < GUARD)}
    if not mids:
        return {}
    q = pairs_df[pairs_df.mid.isin(mids)].copy()
    if not len(q):
        return {}
    if agree == 4:
        q = q[q.n_agree == 4]
        q['margin'] = q.margin44
        if pop == 'covered5':
            q = q[q.gl_agrees]
        if pop == 'covered_b':
            q = q[q.fused44 > 0]
    else:
        q = q[q.n_agree >= 3]
        q['margin'] = q.margin_k
    if not len(q):
        return {}
    q = q.sort_values(['mid', 'margin', 'fused', 'rank'], ascending=[True, False, False, True])
    best = q.groupby('mid', as_index=False).first()
    best = best.sort_values(['margin', 'fused', 'mid'], ascending=[False, False, True])
    if cap is not None:
        best = best.head(cap)
    return dict(zip(best.mid, zip(best.smiles, best.margin)))


def evaluate(fires, uni, half=None):
    """dMRR (denominator N_BENCH), fires-in-half, W, L. half=None -> all."""
    tot = w = l = nf = 0
    for mid, (smi, _m) in fires.items():
        u = uni[mid]
        if half is not None and u['half'] != half:
            continue
        nf += 1
        tot += u['drr'].get(smi, 0.0)
        o = u['out'].get(smi)
        w += (o == 'W')
        l += (o == 'L')
    return dict(dMRR=tot / N_BENCH, fires=nf, W=w, L=l)


def grid_families():
    fam = {
        'cap': [(('blind', 4, c, True), f'cap{c}') for c in (15, 25, 40, None)],
        'agree': [(('blind', k, 15, True), f'{k}of4') for k in (4, 3)],
        'guard': [(('blind', 4, 15, g), f'guard{"on" if g else "off"}') for g in (True, False)],
        'covered': [(('covered5', 4, 15, True), 'cov5of5'),
                    (('covered_b', 4, 15, True), 'cov4of4_fusedpos'),
                    (('covered5', 4, None, True), 'cov5of5_allcap')],
    }
    return fam


def bootstrap_ci(fires, uni, half_name, rng, iters=10000):
    half_mids = sorted(m for m, u in uni.items() if u['half'] == half_name)
    vals = np.array([uni[m]['drr'].get(fires[m][0], 0.0) if m in fires else 0.0 for m in half_mids], dtype=np.float64)
    n = len(half_mids)
    if n == 0:
        return (0.0, 0.0)
    idx = rng.integers(0, n, size=(iters, n))
    stats = vals[idx].sum(axis=1) / N_BENCH
    return (float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5)))


def jitter_pairs(uni, rng, jitter=True):
    """Rebuild pair margins from (optionally jittered) raws — swap-cell z semantics."""
    from measure_pairs import c2_z, LAMS_A, LAMS_5
    rows = []
    for mid, u in uni.items():
        smis = u['smis']
        raws = u['raws']
        if jitter:
            jr = []
            for si in range(4):
                fin = [x for x in raws[si] if x is not None and math.isfinite(x)]
                sd = float(np.std(fin)) if len(fin) >= 2 else 0.0
                sig = 0.02 * sd
                jr.append([None if x is None else x + sig * float(rng.standard_normal()) for x in raws[si]])
            raws = jr
        glr = u['gl']
        Zgl = c2_z(glr, [v is not None for v in glr])
        rl = [raws[si][0] for si in range(4)]
        if not all(x is not None and math.isfinite(x) for x in rl):
            continue
        Z = [c2_z(raws[si], [x is not None and math.isfinite(x) for x in raws[si]]) for si in range(4)]
        zl = [Z[si][0] for si in range(4)]
        for i in range(1, len(smis)):
            rc = [raws[si][i] for si in range(4)]
            if not all(x is not None and math.isfinite(x) for x in rc):
                continue
            n_agree = sum(1 for si in range(4) if rc[si] > rl[si])
            dz = [(Z[si][i] - zl[si]) if (math.isfinite(Z[si][i]) and math.isfinite(zl[si])) else np.nan for si in range(4)]
            margin44 = min(dz) if all(math.isfinite(v) for v in dz) else np.nan
            agree_idx = [si for si in range(4) if rc[si] > rl[si]]
            mk = min([dz[si] for si in agree_idx if math.isfinite(dz[si])], default=np.nan) if agree_idx else np.nan
            if u['has_gl']:
                gdz = (Zgl[i] - Zgl[0]) if (math.isfinite(Zgl[i]) and math.isfinite(Zgl[0])) else np.nan
                parts = [(gdz if math.isfinite(gdz) else 0.0)] + [(d if math.isfinite(d) else 0.0) for d in dz]
                fused = sum(l * p for l, p in zip(LAMS_5, parts))
                fused44 = fused if (math.isfinite(gdz) and all(math.isfinite(v) for v in dz)) else np.nan
            else:
                gdz = np.nan
                parts = [(d if math.isfinite(d) else 0.0) for d in dz]
                fused = sum(l * p for l, p in zip(LAMS_A, parts))
                fused44 = fused if all(math.isfinite(v) for v in dz) else np.nan
            rows.append(dict(mid=mid, smiles=smis[i], rank=i + 1, n_agree=n_agree,
                             margin44=margin44, margin_k=mk, fused=fused, fused44=fused44,
                             gl_agrees=bool(math.isfinite(gdz) and gdz > 0)))
    return pd.DataFrame(rows)


def main():
    pairs = pd.read_parquet(os.path.join(OUT, 'pairs_npc.parquet'))
    mols_all = pd.read_parquet(os.path.join(OUT, 'mols_npc.parquet'))
    mols = mols_all[mols_all.eligible == True].copy()  # noqa: E712
    uni = build_universe(pairs, mols)
    rng = np.random.default_rng(0)
    fam = grid_families()

    real = {}
    for family, cfgs in fam.items():
        for cfg, name in cfgs:
            fires = fires_from_pairs(pairs, uni, cfg)
            e_all, e_fit, e_test = evaluate(fires, uni), evaluate(fires, uni, 'fit'), evaluate(fires, uni, 'test')
            ci = bootstrap_ci(fires, uni, 'test', np.random.default_rng(0))
            real[(family, name)] = dict(cfg=cfg, all=e_all, fit=e_fit, test=e_test, ci=ci)

    N_DRAWS = 120
    jit = {family: [] for family in fam}
    for d in range(N_DRAWS):
        jp = jitter_pairs(uni, rng, jitter=True)
        for family, cfgs in fam.items():
            best = None
            for cfg, name in cfgs:
                fires = fires_from_pairs(jp, uni, cfg)
                e_fit = evaluate(fires, uni, 'fit')
                if best is None or e_fit['dMRR'] > best[0]:
                    best = (e_fit['dMRR'], fires)
            e_test = evaluate(best[1], uni, 'test')
            jit[family].append(dict(fit=best[0], test=e_test['dMRR'], fires=e_test['fires'], W=e_test['W'], L=e_test['L']))
        if (d + 1) % 20 == 0:
            print(f'jitter draw {d+1}/{N_DRAWS}', flush=True)

    rows = []
    for family, cfgs in fam.items():
        j = np.array([x['test'] for x in jit[family]], dtype=np.float64)
        jf = np.array([x['fit'] for x in jit[family]], dtype=np.float64)
        for cfg, name in cfgs:
            r = real[(family, name)]
            rows.append(dict(
                family=family, arm=name, fires=r['all']['fires'], W=r['all']['W'], L=r['all']['L'],
                precision=round(r['all']['W'] / (r['all']['W'] + r['all']['L']), 3) if (r['all']['W'] + r['all']['L']) else float('nan'),
                fit_dMRR=round(r['fit']['dMRR'], 5), test_dMRR=round(r['test']['dMRR'], 5),
                test_CI=f"[{r['ci'][0]:+.5f},{r['ci'][1]:+.5f}]",
                test_WL=f"{r['test']['W']}/{r['test']['L']}",
                jit_fit_med=round(float(np.median(jf)), 5),
                jit_test_med=round(float(np.median(j)), 5), jit_test_p90=round(float(np.percentile(j, 90)), 5),
                beats_jit_p90=bool(r['test']['dMRR'] > float(np.percentile(j, 90))),
                beats_jit_med=bool(r['test']['dMRR'] > float(np.median(j)))))
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(OUT, 'arm_table.csv'), index=False)
    json.dump({f'{k[0]}|{k[1]}': dict(cfg=v['cfg'], all=v['all'], fit=v['fit'], test=v['test'], ci=v['ci'])
               for k, v in real.items()}, open(os.path.join(OUT, 'arms_real.json'), 'w'), indent=1, default=str)
    json.dump(jit, open(os.path.join(OUT, 'arms_jitter.json'), 'w'), indent=1)
    pd.set_option('display.width', 250)
    print(tab.to_string(index=False))


if __name__ == '__main__':
    main()
