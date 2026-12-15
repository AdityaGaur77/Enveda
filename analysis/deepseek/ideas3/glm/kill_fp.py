"""Kill test for ideas3/glm: fingerprint-evidence readout arms + free row arms, bench_npc.

Baseline (an_iso75/an_swap_main): fused = z(sc) + z(gl) + z(pop), sc = cos/T + 2*fp (row-mean),
gl = ftA scores, pop = PubChem prior. Molecules: 655 covered (nn + ftA).

Preregistered arms (all from one forward-pass dump, no refitting of anything else):
  A0  sc' = cos/T only (control: drop the fp term entirely; no fitted parameter)
  A1  sc' = cos/T + 2*fp2   fp2 = mean_i |P_i| * a_i,  a_i = +1 if (P_i>0)==(F_i==1) else -1
  A2  sc' = cos/T + 2*fp1   fp1 = sum_i c_i a_i / sum_i c_i,  c_i = |2*sigmoid(P_i)-1|
  B0  fused + w*z(fp_raw)   (control: incumbent fp as its own z-channel; w fitted on fit half)
  B1  fused + w*z(fp1)      (evidence readout as its own z-channel; w fitted on fit half)
  R1  rows aggregated mean - lam*std of per-row sc (lam fitted on fit half; single-row unchanged)
  R2  rows with |ppm|>20 (precursor inconsistent with annotated adduct) dropped before row-mean

Protocol: md5(mid) parity split (0 = fit, 1 = test); the single scalar (w / lam) per arm family is
chosen on the fit half by tie-averaged MRR@25 and reported on the test half as paired dMRR vs the
baseline with a 10k-resample bootstrap CI and rank-1 W/L. GO bar (preregistered): test-half dMRR
CI > 0 AND test-half W-L >= 3 AND fit-half dMRR same sign.
"""
import hashlib, json, pickle
import numpy as np

ROOT = r'C:/Users/adity/Downloads/Enveda'
D = f'{ROOT}/analysis/deepseek/ideas3/glm'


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


def sigmoid(x):
    x = np.clip(x, -30, 30)
    return 1.0 / (1.0 + np.exp(-x))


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
        P, F = m['P'].astype(np.float64), m['F'].astype(np.float64)  # (R,B),(C,B)
        a = np.where((P[:, None, :] > 0) == (F[None, :, :] == 1), 1.0, -1.0)  # (R,C,B)
        fp2 = (np.abs(P)[:, None, :] * a).sum(-1) / P.shape[1]
        c = np.abs(2 * sigmoid(P) - 1.0)  # (R,B)
        fp1 = (c[:, None, :] * a).sum(-1) / (c.sum(-1)[:, None] + 1e-12)
        cos_mean, fp_mean = m['cos_raw'].mean(0), m['fp_raw'].mean(0)
        sc_base = cos_mean / T + FPW * fp_mean
        sc_a0 = cos_mean / T
        sc_a1 = cos_mean / T + FPW * fp2.mean(0)
        sc_a2 = cos_mean / T + FPW * fp1.mean(0)
        # row arms
        sc_rows = m['cos_raw'] / T + FPW * m['fp_raw']  # (R,C)
        ppm = np.array([r['ppm'] if np.isfinite(r['ppm']) else np.inf for r in m['rows']])
        bad = np.abs(ppm) > 20
        keep = ~bad
        if keep.sum() == 0:
            keep = np.ones(len(ppm), bool)
        sc_r2 = (m['cos_raw'][keep].mean(0) / T + FPW * m['fp_raw'][keep].mean(0))
        mols.append(dict(mid=mid, y=m['y'], pop=m['pop'], gl=gl, sc_base=sc_base,
                         sc_a0=sc_a0, sc_a1=sc_a1, sc_a2=sc_a2,
                         sc_rows=sc_rows, sc_r2=sc_r2, fp_mean=fp_mean, fp1=fp1.mean(0),
                         nrow=sc_rows.shape[0], nbad=int(bad.sum()),
                         half=int(hashlib.md5(mid.encode()).hexdigest(), 16) % 2))
    print('molecules with nn+gl:', len(mols), '| fit/test:', sum(x['half'] == 0 for x in mols), '/', sum(x['half'] == 1 for x in mols))
    print('multi-row molecules:', sum(x['nrow'] > 1 for x in mols), '| rows dropped by R2:', sum(x['nbad'] for x in mols))

    def fused(g, sc, extra=None, w=0.0):
        f = z(sc) + z(g['gl']) + z(g['pop'])
        if extra is not None:
            f = f + w * z(extra)
        return f

    base = [fused(g, g['sc_base']) for g in mols]
    base_mrr = np.array([mrr_tieavg(f, g['y']) for f, g in zip(base, mols)])
    print('baseline MRR@25 tie-avg: %.4f (fit %.4f / test %.4f)' % (
        base_mrr.mean(), base_mrr[[i for i, g in enumerate(mols) if g['half'] == 0]].mean(),
        base_mrr[[i for i, g in enumerate(mols) if g['half'] == 1]].mean()))

    rng = np.random.default_rng(0)
    test_idx = np.array([i for i, g in enumerate(mols) if g['half'] == 1])
    fit_idx = np.array([i for i, g in enumerate(mols) if g['half'] == 0])

    def evaluate(name, sc_key, extra_key=None, grid=None, label=''):
        # pick parameter on fit half (if any), then paired dMRR on test half
        best, best_v = None, -9
        for wv in (grid or [0.0]):
            dm = []
            for i in fit_idx:
                g = mols[i]
                f = fused(g, g[sc_key], g[extra_key] if extra_key else None, wv)
                dm.append(mrr_tieavg(f, g['y']) - base_mrr[i])
            v = float(np.mean(dm))
            if v > best_v:
                best_v, best = v, wv
        wv = best
        dm_fit, dm_test, W, L, bc = [], [], 0, 0, 0
        arm_test = []
        for i, g in enumerate(mols):
            f = fused(g, g[sc_key], g[extra_key] if extra_key else None, wv)
            dmi = mrr_tieavg(f, g['y']) - base_mrr[i]
            (dm_fit if g['half'] == 0 else dm_test).append(dmi)
            if g['half'] == 1:
                arm_test.append(mrr_tieavg(f, g['y']))
                r1a = int(g['y'][np.argmax(f)])
                r1b = int(g['y'][np.argmax(base[i])])
                if r1a and not r1b:
                    W += 1
                if r1b and not r1a:
                    L += 1
        dm_test = np.array(dm_test)
        boots = np.array([dm_test[rng.integers(0, len(dm_test), len(dm_test))].mean() for _ in range(10000)])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        print('%-4s %-28s w*=%-5s | fit dMRR %+ .4f | test dMRR %+ .4f [ %+ .4f, %+ .4f ] | W-L %+ d (W %d L %d)' % (
            name, label, wv, np.mean(dm_fit), dm_test.mean(), lo, hi, W - L, W, L))
        return dm_test.mean(), lo, hi, W - L, np.mean(dm_fit)

    print('\n--- arms (fit half picks the single scalar; test half decides) ---')
    evaluate('A0', 'sc_a0', None, [0.0], 'cos only, fp dropped')
    evaluate('A1', 'sc_a1', None, [0.0], 'conf-weighted fp inside sc')
    evaluate('A2', 'sc_a2', None, [0.0], 'full-agreement fp inside sc')
    evaluate('B0', 'sc_base', 'fp_mean', [0.25, 0.5, 1.0, 1.5, 2.0], 'incumbent fp as z-channel')
    evaluate('B1', 'sc_base', 'fp1', [0.25, 0.5, 1.0, 1.5, 2.0], 'evidence fp1 as z-channel')
    # R1: mean - lam*std over rows; single-row molecules unchanged (std=0)
    lam_grid = (0.25, 0.5, 1.0)
    best, best_v = None, -9
    for lam in lam_grid:
        dm = []
        for i in fit_idx:
            g = mols[i]
            s = g['sc_rows']
            sc = s.mean(0) - lam * (s.std(0) if s.shape[0] > 1 else 0.0)
            f = fused(g, sc)
            dm.append(mrr_tieavg(f, g['y']) - base_mrr[i])
        v = float(np.mean(dm))
        if v > best_v:
            best_v, best = v, lam
    lam = best
    dm_fit, dm_test, W, L = [], [], 0, 0
    for i, g in enumerate(mols):
        s = g['sc_rows']
        sc = s.mean(0) - lam * (s.std(0) if s.shape[0] > 1 else 0.0)
        f = fused(g, sc)
        dmi = mrr_tieavg(f, g['y']) - base_mrr[i]
        (dm_fit if g['half'] == 0 else dm_test).append(dmi)
        if g['half'] == 1:
            r1a = int(g['y'][np.argmax(f)]); r1b = int(g['y'][np.argmax(base[i])])
            W += 1 if (r1a and not r1b) else 0
            L += 1 if (r1b and not r1a) else 0
    dm_test = np.array(dm_test)
    boots = np.array([dm_test[rng.integers(0, len(dm_test), len(dm_test))].mean() for _ in range(10000)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print('%-4s %-28s l*=%-5s | fit dMRR %+ .4f | test dMRR %+ .4f [ %+ .4f, %+ .4f ] | W-L %+ d (W %d L %d)' % (
        'R1', 'mean-lam*std over rows', lam, np.mean(dm_fit), dm_test.mean(), lo, hi, W - L, W, L))
    evaluate('R2', 'sc_r2', None, [0.0], 'drop ppm-inconsistent rows')


if __name__ == '__main__':
    main()
