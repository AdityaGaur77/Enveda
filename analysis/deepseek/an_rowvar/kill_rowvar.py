"""TASK_AN_ROWVAR: sign-flipped row-variance arms (R1n, R1m) on bench_npc.

R1 (mean - lam*std over a molecule's spectra rows) was significantly NEGATIVE on the
bench_npc test half: -0.0083 [-0.0175, -0.0006], 1W/5L. This kill test flips the sign:
  R1n  sc' = mean_i sc_i + lam * std_i(sc)              (lam > 0)
  R1m  sc' = mean_i sc_i + lam * (max_i sc_i - mean_i sc_i)
sc_i = cos_i/T + fpw*fp_i is the per-row neural channel; rows = the molecule's query
spectra (collision-energy ladders, and for 202/1016 dump molecules mixed adducts).

PREREGISTERED (written before any test-half number was seen):
  * lam grid for BOTH arms: (0.25, 0.5, 1.0, 2.0, 4.0). R1's old grid topped at 1.0 and
    its fit-half pick sat on that boundary, so the live region may lie above 1; 4 is the
    near rank-by-std end. No other grid will be tried.
  * one scalar per arm family picked on the md5 fit half (tie-avg dMRR@25); GO bar:
    bench test-half bootstrap CI > 0.
  * anchor: R1 (old grid 0.25/0.5/1.0) rerun first and must reproduce fit +0.0065 /
    test -0.0083, 1W/5L. The rng stream is compensated for the five evaluate()
    bootstraps (A0,A1,A2,B0,B1) that ran before R1 in kill_fp.py, each 10000 x
    (0, n_test, n_test) draws, so its CI should reproduce too.
  * D0 (rank candidates by row-std alone, parameter-free) is a mechanism diagnostic,
    NOT a GO arm.
Protocol otherwise = analysis/deepseek/ideas3/glm/kill_fp.py: 655 nn+ftA molecules,
md5 parity fit/test 322/333, fused = z(sc)+z(gl)+z(pop), 10k bootstrap, rank-1 W/L,
tie-averaged MRR@25. Rows control: test-half dMRR stratified by n_rows 2 / 3 / 4+
(n_rows is constant within a molecule, so the confound can only act across molecules;
the strata show where any effect lives) and by same- vs mixed-adduct row sets.
"""
import collections
import hashlib
import json
import pickle

import numpy as np

ROOT = r'C:/Users/adity/Downloads/Enveda'
D = f'{ROOT}/analysis/deepseek/ideas3/glm'
LAM_GRID = (0.25, 0.5, 1.0, 2.0, 4.0)   # preregistered for R1n and R1m
LAM_OLD = (0.25, 0.5, 1.0)              # R1 anchor: ideas3 grid


def z(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / (v.std() + 1e-9)


def mrr_tieavg(scores, y):
    s = np.asarray(scores, float)
    order = np.argsort(-s, kind='stable')
    ti = int(np.where(y[order] == 1)[0][0])
    ss = s[order]
    lo = ti
    while lo > 0 and ss[lo - 1] == ss[ti]:
        lo -= 1
    hi = ti
    while hi + 1 < len(ss) and ss[hi + 1] == ss[ti]:
        hi += 1
    b = hi - lo + 1
    return float(np.mean([1.0 / (lo + j + 1) for j in range(b)]))


def boot_ci(dm, rng):
    dm = np.asarray(dm, float)
    boots = np.array([dm[rng.integers(0, len(dm), len(dm))].mean() for _ in range(10000)])
    return np.percentile(boots, [2.5, 97.5])


def main():
    d = pickle.load(open(f'{D}/dump_npc.pkl', 'rb'))
    T, FPW = d['temperature'], d['fpw']
    gl_raw = json.load(open(f'{ROOT}/work/r1bench/scores_glacier_ftA_bench_npc.json'))
    mols = []
    for mid, m in d['mols'].items():
        gm = gl_raw.get(mid) or {}
        if not gm:
            continue
        gl = np.array([gm.get(sm, np.nan) for sm in m['smiles']], float)
        gl = np.nan_to_num(gl, nan=np.nanmin(gl) if np.isfinite(gl).any() else 0.0)
        s = m['cos_raw'] / T + FPW * m['fp_raw']              # (R,C) per-row neural channel
        R, C = s.shape
        mean = s.mean(0)
        std = s.std(0) if R > 1 else np.zeros(C)
        gap = (s.max(0) - mean) if R > 1 else np.zeros(C)
        cos_mean, fp_mean = m['cos_raw'].mean(0), m['fp_raw'].mean(0)
        sc_base = cos_mean / T + FPW * fp_mean                # kill_fp's exact baseline sc
        adds = {r['adduct'] for r in m['rows']}
        mols.append(dict(mid=mid, y=m['y'], pop=m['pop'], gl=gl, sc_base=sc_base,
                         std=std, gap=gap, nrow=R, mixed=len(adds) > 1,
                         half=int(hashlib.md5(mid.encode()).hexdigest(), 16) % 2))
    n_fit = sum(g['half'] == 0 for g in mols)
    n_test = sum(g['half'] == 1 for g in mols)
    assert (len(mols), n_fit, n_test) == (655, 322, 333), (len(mols), n_fit, n_test)
    print('molecules with nn+gl: %d | fit/test: %d/%d' % (len(mols), n_fit, n_test))
    print('nrow dist (655):', dict(sorted(collections.Counter(g['nrow'] for g in mols).items())))
    print('multi-row mols: %d | of which mixed-adduct rows: %d' % (
        sum(g['nrow'] > 1 for g in mols), sum(g['nrow'] > 1 and g['mixed'] for g in mols)))

    def fused(g, sc):
        return z(sc) + z(g['gl']) + z(g['pop'])

    base = [fused(g, g['sc_base']) for g in mols]
    base_mrr = np.array([mrr_tieavg(f, g['y']) for f, g in zip(base, mols)])
    print('baseline MRR@25 tie-avg: %.4f (fit %.4f / test %.4f)' % (
        base_mrr.mean(), base_mrr[[i for i, g in enumerate(mols) if g['half'] == 0]].mean(),
        base_mrr[[i for i, g in enumerate(mols) if g['half'] == 1]].mean()))

    rng = np.random.default_rng(0)
    for _ in range(5):                      # rng compensation for kill_fp's A0,A1,A2,B0,B1
        for _ in range(10000):
            rng.integers(0, n_test, n_test)

    results = {}

    def arm(name, key, grid, label):
        best, best_v = None, -9.0
        for lam in grid:
            dm = []
            for i, g in enumerate(mols):
                if g['half'] != 0:
                    continue
                f = fused(g, g['sc_base'] + lam * g[key])
                dm.append(mrr_tieavg(f, g['y']) - base_mrr[i])
            v = float(np.mean(dm))
            print('   grid %-4s lam=%+-5g fit dMRR %+.4f' % (name, lam, v))
            if v > best_v:
                best_v, best = v, lam
        lam = best
        dm_fit, dm_test, per = [], [], {}
        W = L = 0
        for i, g in enumerate(mols):
            f = fused(g, g['sc_base'] + lam * g[key])
            dmi = mrr_tieavg(f, g['y']) - base_mrr[i]
            wl = 0
            if g['half'] == 1:
                dm_test.append(dmi)
                r1a = int(g['y'][np.argmax(f)])
                r1b = int(g['y'][np.argmax(base[i])])
                if r1a and not r1b:
                    W += 1
                    wl = 1
                if r1b and not r1a:
                    L += 1
                    wl = -1
            else:
                dm_fit.append(dmi)
            per[i] = (dmi, wl)
        lo, hi = boot_ci(dm_test, rng)
        print('%-4s %-26s l*=%+-5g | fit dMRR %+.4f | test dMRR %+.4f [%+.4f, %+.4f] | W-L %+d (W %d L %d)'
              % (name, label, lam, np.mean(dm_fit), np.mean(dm_test), lo, hi, W - L, W, L))
        results[name] = dict(lam=lam, fit=float(np.mean(dm_fit)), test=float(np.mean(dm_test)),
                             lo=float(lo), hi=float(hi), W=W, L=L, per=per)
        return results[name]

    def diag_arm(name, key, label):
        dm_fit, dm_test, per = [], [], {}
        W = L = 0
        for i, g in enumerate(mols):
            f = fused(g, g[key])
            dmi = mrr_tieavg(f, g['y']) - base_mrr[i]
            wl = 0
            if g['half'] == 1:
                dm_test.append(dmi)
                r1a = int(g['y'][np.argmax(f)])
                r1b = int(g['y'][np.argmax(base[i])])
                if r1a and not r1b:
                    W += 1
                    wl = 1
                if r1b and not r1a:
                    L += 1
                    wl = -1
            else:
                dm_fit.append(dmi)
            per[i] = (dmi, wl)
        lo, hi = boot_ci(dm_test, rng)
        print('%-4s %-26s (no parameter) | fit dMRR %+.4f | test dMRR %+.4f [%+.4f, %+.4f] | W-L %+d (W %d L %d)'
              % (name, label, np.mean(dm_fit), np.mean(dm_test), lo, hi, W - L, W, L))
        results[name] = dict(per=per)

    print('--- anchor: R1 rerun (old grid, sign as in ideas3) ---')
    r1 = arm('R1', 'std', tuple(-x for x in LAM_OLD), 'anchor: mean-lam*std')
    ok = abs(r1['fit'] - 0.0065) < 5e-4 and abs(r1['test'] + 0.0083) < 5e-4 and (r1['W'], r1['L']) == (1, 5)
    print('ANCHOR R1 reproduction: %s (expect fit +0.0065, test -0.0083, 1W/5L, CI [-0.0175, -0.0006])'
          % ('PASS' if ok else 'FAIL'))

    print('--- preregistered arms (fit half picks lam; test half decides) ---')
    arm('R1n', 'std', LAM_GRID, 'mean+lam*std over rows')
    arm('R1m', 'gap', LAM_GRID, 'mean+lam*(max-mean) rows')
    diag_arm('D0', 'std', 'DIAGNOSTIC rank by row-std alone')

    print('--- rows control: test-half dMRR stratified (n_rows is constant within a molecule) ---')
    strata = (('rows=2', lambda g: g['nrow'] == 2), ('rows=3', lambda g: g['nrow'] == 3),
              ('rows>=4', lambda g: g['nrow'] >= 4),
              ('multi same-adduct', lambda g: g['nrow'] > 1 and not g['mixed']),
              ('multi mixed-adduct', lambda g: g['nrow'] > 1 and g['mixed']))
    for name in ('R1n', 'R1m'):
        per = results[name]['per']
        for lab, sel in strata:
            idx = [i for i, g in enumerate(mols) if g['half'] == 1 and sel(g)]
            dm = np.array([per[i][0] for i in idx])
            W = sum(per[i][1] == 1 for i in idx)
            L = sum(per[i][1] == -1 for i in idx)
            print('   %-4s %-19s n=%-3d test dMRR %+.4f | W-L %+d' % (name, lab, len(idx), dm.mean(), W - L))

    print('--- mechanism diagnostics ---')
    mx = max((float(np.abs(g['std'] - g['gap']).max()) for g in mols if g['nrow'] == 2), default=0.0)
    print('R==2: max |std - (max-mean)| = %.2e  (R1n and R1m coincide on 2-row molecules up to lam)' % mx)
    for b in (2, 3, 4):
        sel = [g for g in mols if g['nrow'] == b or (b == 4 and g['nrow'] > 4)]
        st = [g['std'].mean() for g in sel]
        co = [float(np.corrcoef(g['sc_base'], g['std'])[0, 1]) for g in sel
              if g['nrow'] >= 3 and g['sc_base'].std() > 1e-12 and g['std'].std() > 1e-12]
        lab = '4+' if b == 4 else str(b)
        print('   rows=%-2s n=%-3d median per-mol mean-std %.4f | median corr(mean,std) %+.3f (n=%d)'
              % (lab, len(sel), float(np.median(st)), float(np.median(co)) if co else float('nan'), len(co)))


if __name__ == '__main__':
    main()
