"""R5_SWAPBENCH stage 2b: pair table for the v69-fair judge (secondary instrument).
Leader/top-25 = the judge's own shipped list (sub_rank); GL/ICE/lib_max = the judge's real columns.
Challengers = same-formula, different-metric-key rows with sub_rank 2..25 and all-4 finite raws.
Output: analysis/deepseek/r5bench/pairs_judge.parquet, mols_judge.parquet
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
from measure_pairs import c2_z, LAMS_A, LAMS_5, LAMS_6, mol_mode  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
NEUR = ('v10', 'v9', 'cp', 'v11')


def main():
    meta = pd.read_parquet(os.path.join(OUT, 'judge_meta.parquet'))
    scores = json.load(open(os.path.join(OUT, 'scores_jnliang4_judge.json'), encoding='utf-8'))
    formula, key = B.chem()
    pair_rows, mol_rows = [], []
    for mid, g in meta.groupby('mid'):
        g = g.sort_values('sub_rank')
        smis = [str(s) for s in g.smiles]
        if len(smis) < 2:
            continue
        leader = smis[0]
        if leader in B.C2_BAD or key(leader) is None:
            continue
        sd = scores.get(mid) or {}
        raws = [[(sd.get(s) or [None] * 4)[si] if sd.get(s) else None for s in smis] for si in range(4)]
        okfin = [[r is not None and math.isfinite(r) for r in rv] for rv in raws]
        rl = [raws[si][0] for si in range(4)]
        if not all(x is not None for x in rl):
            continue
        Z = [c2_z(raws[si], okfin[si]) for si in range(4)]
        zl = [Z[si][0] for si in range(4)]
        fl = formula(leader)
        kl = key(leader)
        gl_map = {str(r.smiles): (None if pd.isna(r.gl) else float(r.gl)) for r in g.itertuples(index=False)}
        ice_map = {str(r.smiles): (None if pd.isna(r.ice) else float(r.ice)) for r in g.itertuples(index=False)}
        lib_max = float(g.lib_max.dropna().iloc[0]) if g.lib_max.notna().any() else 0.0
        has_i = any(v is not None for v in ice_map.values())
        has_g = any(v is not None for v in gl_map.values())
        # z for ICE/GL over the shipped list
        Zi = c2_z([ice_map.get(s) for s in smis], [ice_map.get(s) is not None for s in smis])
        Zg = c2_z([gl_map.get(s) for s in smis], [gl_map.get(s) is not None for s in smis])
        n_any = 0
        for i in range(1, len(smis)):
            s = smis[i]
            if s in B.C2_BAD or not fl or formula(s) != fl:
                continue
            ks = key(s)
            if ks is None or ks == kl:
                continue
            rc = [raws[si][i] for si in range(4)]
            if not all(x is not None and math.isfinite(x) for x in rc):
                continue
            n_any += 1
            n_agree = sum(1 for si in range(4) if rc[si] > rl[si])
            dz = [(Z[si][i] - zl[si]) if (math.isfinite(Z[si][i]) and math.isfinite(zl[si])) else np.nan for si in range(4)]
            margin44 = min(dz) if all(math.isfinite(v) for v in dz) else np.nan
            agree_idx = [si for si in range(4) if rc[si] > rl[si]]
            mk = min([dz[si] for si in agree_idx if math.isfinite(dz[si])], default=np.nan) if agree_idx else np.nan
            idz = (Zi[i] - Zi[0]) if (math.isfinite(Zi[i]) and math.isfinite(Zi[0])) else np.nan
            gdz = (Zg[i] - Zg[0]) if (math.isfinite(Zg[i]) and math.isfinite(Zg[0])) else np.nan
            # e160 fused by coverage
            if has_i and has_g:
                lams = LAMS_6
                parts = [idz, gdz] + dz
            elif has_i:
                lams = LAMS_5[:1] + LAMS_5[1:]
                parts = [idz] + dz
            elif has_g:
                lams = LAMS_5
                parts = [gdz] + dz
            else:
                lams = LAMS_A
                parts = dz
            parts0 = [p if math.isfinite(p) else 0.0 for p in parts]
            fused = sum(l * p for l, p in zip(lams, parts0))
            pair_rows.append(dict(mid=mid, smiles=s, rank=i + 1, n_agree=n_agree,
                                  margin44=margin44, margin_k=mk, fused=fused, fused44=margin44,
                                  gl_dz=gdz, ice_dz=idz,
                                  gl_agrees=bool(math.isfinite(gdz) and gdz > 0),
                                  ice_agrees=bool(math.isfinite(idz) and idz > 0),
                                  chal_is_truth=bool(s == g.is_truth.astype(bool).pipe(lambda x: x).max() and s in set(g.loc[g.is_truth == 1, 'smiles'])),
                                  leader_is_truth=bool(leader in set(g.loc[g.is_truth == 1, 'smiles']))))
        truth_smis = set(g.loc[g.is_truth == 1, 'smiles'].astype(str))
        mol_rows.append(dict(mid=mid, eligible=n_any > 0, reason='' if n_any else 'no_challenger',
                             leader=leader, leader_truth=bool(leader in truth_smis), has_gl=has_g, has_ice=has_i,
                             lib_max=lib_max, half=B.md5_half(mid), n_cands=len(smis),
                             n_scored=sum(1 for s in smis if sd.get(s))))
    pd.DataFrame(pair_rows).to_parquet(os.path.join(OUT, 'pairs_judge.parquet'))
    pd.DataFrame(mol_rows).to_parquet(os.path.join(OUT, 'mols_judge.parquet'))
    p = pd.DataFrame(pair_rows)
    print('judge pairs:', len(p), '| 4/4:', int((p.n_agree == 4).sum()) if len(p) else 0,
          '| mols:', len(set(p.mid)) if len(p) else 0)


if __name__ == '__main__':
    main()
