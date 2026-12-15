"""STRONGBASE arms on the real pipeline's own pre-fusion order (v66 SIM shards).

The base is `fused_rank` in work/out_v66-sim*/rank_rows.parquet: one row per candidate of the molecule's
fused list BEFORE the ICEBERG/GLACIER re-ordering (see the v66 dump comment). Verified: re-running
gl_fuse.rerank_multi on that order with the deployed lams (ICE 1.0, GL 1.5) reproduces the submitted
`final_rank` exactly for 636/690 molecules -> fused_rank is the real pre-fusion list, final_rank the shipped one.

So this is the honest strong base: real 0.51x pipeline code, SIM_DETRAIN=1 (pool rows replaced by non-train
structures), truth always reachable. Base MRR ~0.55 vs the old popularity bench's 0.40.

Arms are one change each off kz [0.5,0.5] on that base. ICE has NO scores here (ICE_MAX_MOLS=0 in the SIM config,
`ice` non-null on 1.4 % of rows), so ICE-weight arms are not measurable on this instrument; GL is present on 90.7 %
of rows, which makes the GL-weight facts the testable ones.
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
OUT = ROOT / 'analysis/deepseek/work/strongbase'
OUT.mkdir(parents=True, exist_ok=True)

import sys
sys.path.insert(0, str(ROOT / 'ext' / 'ahmedberatozer__casmi26-glacier'))
import gl_fuse  # noqa: E402

NBOOT = 10000


def rr_of(rows, orders):
    out = np.zeros(len(rows))
    for k, (r, o) in enumerate(zip(rows, orders)):
        t = r['truth']
        if t is not None and t in o:
            p = o.index(t)
            if p < 25:
                out[k] = 1.0 / (p + 1)
    return out


def top1_of(rows, orders):
    return np.array([1.0 if o and o[0] == r['truth'] else 0.0 for r, o in zip(rows, orders)])


def buckets(rows, orders):
    r = np.array([o.index(m['truth']) + 1 if m['truth'] in o else 99 for m, o in zip(rows, orders)])
    b = {}
    for name, sel in (('rank1', r == 1), ('2-5', (r >= 2) & (r <= 5)), ('6-25', (r >= 6) & (r <= 25)),
                      ('absent', r > 25)):
        b[name] = (float(sel.mean()), float(np.mean(np.where(sel, 1.0 / np.minimum(r, 99), 0.0))))
    b['mrr'] = float(np.mean(np.where(r <= 25, 1.0 / np.minimum(r, 99), 0.0)))
    return b


def main():
    fs = sorted(glob.glob(str(ROOT / 'work/out_v66-sim*/rank_rows.parquet')))
    d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)

    mols = []
    for mid, g in d.groupby('mid', sort=True):
        g = g.sort_values('fused_rank')
        t = g[g.is_truth == 1]
        if len(t) != 1:
            continue
        smis = g.smiles.tolist()
        fms = g.formula.tolist()
        keys = g.key.tolist()
        gl = dict(zip(smis, g.gl.where(g.gl.notna(), None).tolist()))
        fsc = g.fused_score.tolist()
        mols.append(dict(mid=mid, smis=smis, keys=keys, fms=fms, gl=gl, fsc=fsc,
                         truth=t.smiles.iloc[0], src=str(g.src.iloc[0]),
                         base_rank=int(t.fused_rank.iloc[0]), final_rank=int(t.final_rank.iloc[0]),
                         n=len(smis)))
    print(f'molecules {len(mols)}   mean list {np.mean([m["n"] for m in mols]):.1f}   '
          f'truth in base list {sum(1 for m in mols if m["truth"] in m["smis"])}/{len(mols)}')

    def fuse(m, lam_gl, koff=0, top_n=25, order=None, scores=None):
        order = list(range(m['n'])) if order is None else list(order)
        smis = [m['smis'][i] for i in order]
        keys = [m['keys'][i] for i in order]
        fms = [m['fms'][i] for i in order]
        sc = [1.0 / (koff + i + 1) for i in range(len(order))] if scores is None else [scores[i] for i in order]
        o = gl_fuse.rerank_multi(smis, keys, sc, fms, [m['gl']], [float(lam_gl)],
                                 top_n=min(int(top_n), len(order)), min_covered=2)
        return [order[i] for i in o]

    log = []

    def P(s=''):
        print(s)
        log.append(s)

    base_o = [list(range(m['n'])) for m in mols]
    truth_o = [[m['truth']] if m['truth'] in m['smis'] else [] for m in mols]
    bb = buckets(mols, base_o)
    P('=' * 118)
    P('STRONG BASE = v66 SIM pre-fusion order (`fused_rank`), 693 molecules, real 0.51x pipeline code, SIM_DETRAIN=1')
    P('=' * 118)
    P(f'base (no re-scoring):        MRR {bb["mrr"]:.4f}  top1 {bb["rank1"][0]:.4f}  '
      f'rank1 {bb["rank1"][0]:.3f}  2-5 {bb["2-5"][0]:.3f}  6-25 {bb["6-25"][0]:.3f}  '
      f'absent {bb["absent"][0]:.3f}  mass 2-25 {bb["2-5"][1] + bb["6-25"][1]:.4f}')
    P(f'old popularity bench for scale: base MRR 0.4017 clean / 0.4706 NOT_TRAIN, top1 0.287 / 0.359')
    P('')

    # --- does the harness reproduce the published instrument? -------------------------------
    dev = []
    for m in mols:
        order = list(range(m['n']))
        o = gl_fuse.rerank_multi([m['smis'][i] for i in order], [m['keys'][i] for i in order], m['fsc'],
                                 [m['fms'][i] for i in order], [m['gl']], [1.5],
                                 top_n=len(order), min_covered=2)
        dev.append([order[i] for i in o])
    rd = rr_of(mols, dev)
    td = top1_of(mols, dev)
    P(f'deployed cell replay (fused_score + GL 1.5, whole list): MRR {rd.mean():.4f}  top1 {td.mean():.4f}   '
      f'<- budget.md SIM instrument 0.7294 / 0.543')
    P('')

    # --- kz reference ---------------------------------------------------------------------
    kz = [fuse(m, 0.5) for m in mols]
    r_kz = rr_of(mols, kz)
    t_kz = top1_of(mols, kz)
    r_base = rr_of(mols, base_o)
    P(f'kz [0.5,0.5] on the strong base (top_n 25):   MRR {r_kz.mean():.4f}  top1 {t_kz.mean():.4f}   '
      f'-> fusion worth {r_kz.mean() - r_base.mean():+.4f} over the base')
    P(f'deployed GL 1.5 vs kz 0.5 on the same base:    {rd.mean() - r_kz.mean():+.4f}')
    P('')

    rng = np.random.default_rng(11)
    draws = rng.integers(0, len(mols), size=(NBOOT, len(mols)))
    bd_kz = r_kz[draws].mean(axis=1)
    bd_dev = rd[draws].mean(axis=1)

    def arm(label, orders, ref_kz=True):
        r = rr_of(mols, orders)
        t = top1_of(mols, orders)
        d = r[draws].mean(axis=1) - (bd_kz if ref_kz else bd_dev)
        lo, hi = np.percentile(d, [2.5, 97.5])
        fix = sum(1 for m, o, k in zip(mols, orders, kz) if o[0] == m['truth'] and k[0] != m['truth'])
        brk = sum(1 for m, o, k in zip(mols, orders, kz) if o[0] != m['truth'] and k[0] == m['truth'])
        chg = np.mean([sum(1 for a, b in zip(o, range(len(o))) if a != b) / len(o) for o in orders])
        tag = '*' if lo > 0 else ('-' if hi < 0 else ' ')
        P(f'  {label:26s} MRR {r.mean():.4f}  d {r.mean() - (r_kz.mean() if ref_kz else rd.mean()):+.4f}'
          f' [{lo:+.4f},{hi:+.4f}]{tag}  top1 {t.mean():.4f}  +{fix}/-{brk}  churn {chg:.2f}')

    P('--- one change each, vs kz [0.5,0.5]; CI = 95 % paired bootstrap over molecules ---')
    arm('GL 0.5 -> 0.85', [fuse(m, 0.85) for m in mols])
    arm('GL 0.5 -> 1.0', [fuse(m, 1.0) for m in mols])
    arm('GL 0.5 -> 0.65 ([0.65,0.65])', [fuse(m, 0.65) for m in mols])
    arm('prior 1/(i+1) -> 1/(i+2)', [fuse(m, 0.5, koff=1) for m in mols])
    arm('top_n 25 -> 40 (reach)', [fuse(m, 0.5, top_n=40) for m in mols])
    P(f'  {"ICE 0.5 -> 0.65 ([0.65,0.5])":26s} not measurable: the SIM ran ICE_MAX_MOLS=0, ice non-null on 1.4 % of rows')
    P(f'  {"NLC / NLC+[0.5,0.85]":26s} not measurable: NLC needs spectra; the SIM spectra live only in the Kaggle run')
    P('')
    P('--- the board-like question: each arm vs the DEPLOYED cell (fused_score + GL 1.5) ---')
    for label, orders in (('[0.5,0.5] kz', kz),
                          ('GL 0.85', [fuse(m, 0.85) for m in mols]),
                          ('GL 0.65', [fuse(m, 0.65) for m in mols]),
                          ('1/(i+2)', [fuse(m, 0.5, koff=1) for m in mols])):
        r = rr_of(mols, orders)
        d = r[draws].mean(axis=1) - bd_dev
        lo, hi = np.percentile(d, [2.5, 97.5])
        P(f'  {label:26s} d vs deployed {r.mean() - rd.mean():+.4f} [{lo:+.4f},{hi:+.4f}]  '
          f'top1 {top1_of(mols, orders).mean():.4f}')
    P('')
    P('--- by source (SIM strata; n = molecules) ---')
    for src in sorted({m['src'] for m in mols}):
        rows = [m for m in mols if m['src'] == src]
        bi = [i for i, m in enumerate(mols) if m['src'] == src]
        kb = [kz[i] for i in bi]
        gb = [fuse(m, 0.85) for m in rows]
        P(f'  {src:5s} n={len(rows):3d}  base {rr_of(rows, [list(range(m["n"])) for m in rows]).mean():.4f}  '
          f'kz {rr_of(rows, kb).mean():.4f}  GL0.85 {rr_of(rows, gb).mean():.4f}  '
          f'deployed {rr_of(rows, [dev[i] for i in bi]).mean():.4f}')
    P('')
    P('* = 95 % CI lower bound > 0, - = upper bound < 0, blank = straddles 0.')
    (OUT / 'sim_arms.txt').write_text('\n'.join(log) + '\n', encoding='utf-8')
    print('\nwrote', OUT / 'sim_arms.txt')


if __name__ == '__main__':
    main()
