"""R5_SWAPBENCH stage 2: build the per-(molecule, challenger) pair table from the 4-scorer output.

Faithful to the deployed swap cell (p531s cell_41):
- list = baseline top-25 (dedup), leader = list[0]; skip leader with no metric key or in _C2_BAD
- z per scorer over the list (swap-cell _c2_z: ddof-0 over finite raws; <2 finite -> all NaN; unscored -> NaN)
- challenger eligible for 4/4 iff same formula as leader, different metric key, all 4 raws finite and > leader's
- arm-a margin = min over the 4 z-diffs (finite required); fused margin with e160 lams (blind A; GL-only LAMS_5)
Outputs (analysis/deepseek/r5bench/):
  pairs_npc.parquet   one row per (mid, challenger) with raws, z-diffs, agree count, margins, outcome flags
  mols_npc.parquet    one row per molecule (leader info, coverage, mode, lib_max, half)
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r5bench_base as B  # noqa: E402

LAMS_A = (0.48, 0.22, 0.16, 0.14)          # V10, V9, CP, V11 (blind)
LAMS_5 = (0.34, 0.26, 0.14, 0.14, 0.12)    # GL, V10, V9, CP, V11 (GL only)
LAMS_6 = (0.25, 0.25, 0.22, 0.10, 0.10, 0.08)  # ICE, GL, V10, V9, CP, V11 (both)
NEUR = ('v10', 'v9', 'cp', 'v11')


def c2_z(raws, ok):
    """swap-cell _c2_z over the list: ddof-0 on finite values; <2 finite -> all NaN; unscored -> NaN."""
    a = np.array([r if (o and r is not None and math.isfinite(r)) else np.nan for r, o in zip(raws, ok)], dtype=np.float64)
    fin = np.isfinite(a)
    if fin.sum() < 2:
        return np.full(len(a), np.nan)
    sd = float(np.std(a[fin]))
    if sd < 1e-9:
        return np.where(fin, 0.0, np.nan)
    mu = float(np.mean(a[fin]))
    return np.where(fin, (a - mu) / sd, np.nan)


def build_pairs(lists, scores, half_fn):
    formula, key = B.chem()
    pair_rows, mol_rows = [], []
    for mid, L in lists.items():
        smis = L['top25']
        if len(smis) < 2:
            continue
        leader = L['leader']
        if leader is None or leader in B.C2_BAD or key(leader) is None:
            mol_rows.append(dict(mid=mid, eligible=False, reason='leader_key'))
            continue
        sd = scores.get(mid) or {}
        # raw matrices: per scorer, list-aligned
        raws = []
        for si in range(4):
            raws.append([ (sd.get(s) or [None, None, None, None])[si] if sd.get(s) else None for s in smis ])
        okfin = [[r is not None and math.isfinite(r) for r in rv] for rv in raws]
        rl = [raws[si][0] if okfin[si][0] else None for si in range(4)]
        if not all(x is not None for x in rl):
            mol_rows.append(dict(mid=mid, eligible=False, reason='leader_unscored'))
            continue
        Z = [c2_z(raws[si], okfin[si]) for si in range(4)]
        zl = [Z[si][0] for si in range(4)]
        fl = formula(leader)
        kl = key(leader)
        has_gl = L['has_gl']
        lams = LAMS_5 if has_gl else LAMS_A     # ICE lands later via the on-demand stage
        chals = []
        for rank_i, s in enumerate(smis[1:], start=2):
            if s in B.C2_BAD or not fl or formula(s) != fl:
                continue
            ks = key(s)
            if ks is None or ks == kl:
                continue
            rc = [raws[si][rank_i - 1] for si in range(4)]
            if not all(x is not None and math.isfinite(x) for x in rc):
                continue
            agree = [si for si in range(4) if rc[si] > rl[si]]
            n_agree = len(agree)
            dz = [ (Z[si][rank_i - 1] - zl[si]) if (math.isfinite(Z[si][rank_i - 1]) and math.isfinite(zl[si])) else np.nan for si in range(4) ]
            # fused: GL z-diff first (GL scores live outside the 4-scorer file)
            chals.append(dict(mid=mid, smiles=s, rank=rank_i, n_agree=n_agree,
                              dz0=dz[0], dz1=dz[1], dz2=dz[2], dz3=dz[3],
                              r0=rc[0], r1=rc[1], r2=rc[2], r3=rc[3],
                              rl0=rl[0], rl1=rl[1], rl2=rl[2], rl3=rl[3]))
        if not chals:
            mol_rows.append(dict(mid=mid, eligible=False, reason='no_challenger'))
            continue
        # GL z-diffs (GL scores live outside the 4-scorer file)
        gl_d = L.get('gl_scores') or {}
        gl_raw = [gl_d.get(s) for s in smis]
        gl_ok = [v is not None and math.isfinite(v) for v in gl_raw]
        Zgl = c2_z(gl_raw, gl_ok)
        for c in chals:
            i = c['rank'] - 1
            dz_all4 = [c['dz0'], c['dz1'], c['dz2'], c['dz3']]
            margin44 = min(dz_all4) if all(math.isfinite(v) for v in dz_all4) else np.nan
            agree_idx = [si for si in range(4) if c[f'r{si}'] > c[f'rl{si}']]
            m_k = min([dz_all4[si] for si in agree_idx if math.isfinite(dz_all4[si])], default=np.nan) if agree_idx else np.nan
            if has_gl:
                parts = [ (Zgl[i] - Zgl[0]) if (math.isfinite(Zgl[i]) and math.isfinite(Zgl[0])) else 0.0 ] + \
                        [ (dz if math.isfinite(dz) else 0.0) for dz in dz_all4 ]
                fused = sum(l * p for l, p in zip(LAMS_5, parts))
                fused44 = fused if (math.isfinite(Zgl[i]) and math.isfinite(Zgl[0]) and all(math.isfinite(v) for v in dz_all4)) else np.nan
                gl_dz = (Zgl[i] - Zgl[0]) if (math.isfinite(Zgl[i]) and math.isfinite(Zgl[0])) else np.nan
            else:
                parts = [ (dz if math.isfinite(dz) else 0.0) for dz in dz_all4 ]
                fused = sum(l * p for l, p in zip(LAMS_A, parts))
                fused44 = fused if all(math.isfinite(v) for v in dz_all4) else np.nan
                gl_dz = np.nan
            c.update(margin44=margin44, margin_k=m_k, fused=fused, fused44=fused44, gl_dz=gl_dz,
                     chal_is_truth=bool(s == L['truth']), leader_is_truth=bool(leader == L['truth']),
                     gl_agrees=bool(math.isfinite(gl_dz) and gl_dz > 0))
            pair_rows.append(c)
        mol_rows.append(dict(mid=mid, eligible=True, reason='', leader=leader, leader_truth=bool(leader == L['truth']),
                             n_chals=len(chals), has_gl=has_gl, lib_max=L['lib_max'],
                             mode=mol_mode(L.get('spectra') or []), half=half_fn(mid),
                             n_cands=L['n_cands'],
                             top25=json.dumps(smis),
                             raws4=json.dumps([[None if not okfin[si][i] else raws[si][i] for i in range(len(smis))] for si in range(4)]),
                             gl_raw=json.dumps([None if not o else v for v, o in zip(gl_raw, gl_ok)])))
    return pd.DataFrame(pair_rows), pd.DataFrame(mol_rows)


def mol_mode(spectra):
    modes = {str(s.get('mode') or '') for s in spectra}
    if modes == {'positive'}:
        return 'positive'
    if modes == {'negative'}:
        return 'negative'
    if len(modes) > 1:
        return 'mixed'
    return 'other'


def main():
    scores_path = os.path.join(REPO, 'analysis', 'deepseek', 'r5bench', 'scores_jnliang4_bench_npc.json')
    scores = json.load(open(scores_path, encoding='utf-8'))
    bench = B.load_bench()
    sc, gl, _ = B.load_signals()
    lists = B.baseline_lists(bench, sc, gl)
    for mid, L in lists.items():
        L['gl_scores'] = gl.get(mid) or {}
        L['spectra'] = next(m['spectra'] for m in bench if m['mid'] == mid)
    pairs, mols = build_pairs(lists, scores, B.md5_half)
    out = os.path.dirname(os.path.abspath(__file__))
    json.dump({mid: dict(top25=L['top25'], leader=L['leader']) for mid, L in lists.items()},
              open(os.path.join(out, 'lists_npc.json'), 'w', encoding='utf-8'))
    pairs.to_parquet(os.path.join(out, 'pairs_npc.parquet'))
    mols.to_parquet(os.path.join(out, 'mols_npc.parquet'))
    print('pairs:', len(pairs), 'mols:', len(mols), 'eligible:', int(mols.eligible.sum()) if len(mols) else 0)
    if len(pairs):
        e4 = pairs[pairs.n_agree == 4]
        print('4/4 pairs:', len(e4), 'mols with >=1:', e4.mid.nunique())
        print('of those mols: leader truth', int(e4.groupby('mid').leader_is_truth.first().sum()),
              '| best-margin chal truth', int(e4.loc[e4.groupby("mid").margin44.idxmax()].chal_is_truth.sum()))


if __name__ == '__main__':
    main()
