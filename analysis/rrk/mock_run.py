"""Mock run of the EXACT RRK cell text of kaggle/nn480-rrk on a few hardbench molecules (local paths, CPU, GLACIER via
the fiora venv), then compare its features / GLACIER scores / model scores / truth ranks with the offline tables.

The mock submission row of a molecule = its bench top-20 (base order) + 3 more bench candidates (ranks 21-23, must
stay in place). effective_query_spectra.parquet = the molecule's bench spectra in the test-parquet column names.

python analysis/rrk/mock_run.py [--n 8]
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOTD = 'C:/Users/adity/Downloads/Enveda'
TMP = Path('C:/Users/adity/AppData/Local/Temp/claude/61480f565c2418a6/d7acc883-a8d6-48c8-8072-f6d36e7ab807/scratchpad/rrk_mock')
E = f'{ROOTD}/ext'
sys.path.insert(0, f'{ROOTD}/analysis/hardbench'); sys.path.insert(0, f'{ROOTD}/analysis/hardbench/vendor')
sys.path.insert(0, f'{ROOTD}/analysis/rrk')
import eval_baseline as eb  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=8); a = ap.parse_args()
    D0 = pd.read_parquet(f'{ROOTD}/work/rrk/D_rrk.parquet')
    feats = json.load(open(f'{ROOTD}/analysis/rrk/rrk_features.json'))
    gl = json.load(open(f'{ROOTD}/work/hbglacier/scores_gl_stock.json'))
    S = pd.read_parquet(f'{ROOTD}/work/hardbench/bench_hard_spectra.parquet')
    # pick molecules: truth in top 20, mixed strata, some with GLACIER, one without an [M+H]+ spectrum
    has_mh = set(S.mid[S.adduct == '[M+H]+'])
    m = D0.groupby('mid').agg(t=('is_truth', 'max'), n=('mid', 'size'), st=('stratum', 'first')).reset_index()
    m = m[(m.t == 1) & (m.n == 20)]
    rng = np.random.default_rng(7)
    pick = list(rng.choice(m[(m.st == 'np') & m.mid.isin(has_mh)].mid, a.n - 3, replace=False))
    pick += list(rng.choice(m[(m.st == 'tims') & m.mid.isin(has_mh)].mid, 2, replace=False))
    pick += list(rng.choice(m[(m.st == 'np') & ~m.mid.isin(has_mh)].mid, 1, replace=False))
    C = pd.read_parquet(f'{ROOTD}/work/hardbench/bench_hard.parquet', columns=['mid', 'pid', 'smiles', 'nn', 'nn_ctrl', 'pop'])
    C = C[C.mid.isin(pick)].copy()
    zg = lambda col: C.groupby('mid')[col].transform(lambda v: (v - v.mean()) / (v.std(ddof=0) + 1e-9))
    C['nn_ens'] = 0.5 * zg('nn') + 0.5 * zg('nn_ctrl')
    C['base'] = C.groupby('mid', sort=False).apply(
        lambda g: pd.Series(eb.z(g.nn_ens.values) + 0.5 * eb.z(g['pop'].values), index=g.index)).reset_index(level=0, drop=True)
    C = C.sort_values(['mid', 'base'], ascending=[True, False], kind='stable')
    rows = []
    for mid in pick:
        top = D0[D0.mid == mid].sort_values('base_rank').smiles.tolist()
        rest = [s for s in C[C.mid == mid].smiles if s not in top][:3]
        rows.append((mid, ';'.join(top + rest)))
    TMP.mkdir(parents=True, exist_ok=True); (TMP / 'code').mkdir(exist_ok=True)
    for f in TMP.glob('rrk_gl_out.json*'):
        f.unlink()
    sub = pd.DataFrame(rows, columns=['molecule_id', 'smiles']); sub.to_csv(TMP / 'submission.csv', index=False)
    q = S[S.mid.isin(pick)].rename(columns=dict(mid='molecule_id', mz='ms2_mzs', it='ms2_normalized_intensities',
                                               prec='precursor_mz', mode='ionization_mode', ce_ev='collision_energy_ev'))
    q.to_parquet(TMP / 'effective_query_spectra.parquet', index=False)
    # the exact cell text from the built notebook
    nb = json.load(open(f'{ROOTD}/kaggle/nn480-rrk/casmi26-nn480-rrk.ipynb', encoding='utf-8'))
    src = next(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code' and 'ditygr RRK' in ''.join(c['source']))
    c13 = next(''.join(c['source']) for c in nb['cells'] if 'MODEL_PINS = {' in ''.join(c['source']))
    pins = json.loads(re.search(r'MODEL_PINS = (\{.*?\})', c13, re.S).group(1))
    ctrl = f'{ROOTD}/work/synth_results/A/out_scontrol'
    g = dict(__name__='__rrk_mock__', ROOT=TMP, CODE=TMP / 'code', INPUT=Path(E), NB_T0=time.time(), SAMPLE_IDS=sub.molecule_id.tolist(),
             MODEL_PINS=pins, RRK_DEBUG=True,
             RRK_PATHS_OVERRIDE=dict(
                 san_dir=f'{E}/sanpier__casmi-spectrum-model-v1', san_ckpt=f'{E}/sanpier__casmi-spectrum-model-v1/best_validation_model.pt',
                 ctrl_ckpt=f'{ctrl}/final_model.pt', ctrl_cfg_used=f'{ctrl}/config_used.json',
                 pool_meta=f'{E}/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet',
                 pool_lsid=f'{E}/dmitriigluzdov__casmi26-pubchem-popularity-prior/pool_lsid.npy',
                 pool_lpmid=f'{E}/dmitriigluzdov__casmi26-pubchem-popularity-prior/pool_lpmid.npy',
                 pc_ik14=f'{E}/dmitriigluzdov__casmi26-pubchem-popularity-prior/pc_ik14.npy',
                 pc_lsid=f'{E}/dmitriigluzdov__casmi26-pubchem-popularity-prior/pc_lsid.npy',
                 pc_lpmid=f'{E}/dmitriigluzdov__casmi26-pubchem-popularity-prior/pc_lpmid.npy',
                 chem=f'{E}/ahmedberatozer__casmi26-v4b-models/code/casmi/chem.py',
                 gl_pkg=f'{E}/ahmedberatozer__casmi26-glacier', wheels=None, site='none',
                 python=f'{ROOTD}/work/fiora_venv/Scripts/python.exe', device='cpu',
                 frag_dir=f'{ROOTD}/analysis/hardbench/vendor', check_shas=True))
    t0 = time.time()
    exec(compile(src, 'rrk_cell', 'exec'), g)
    print(f'cell ran in {time.time() - t0:.0f}s')
    rep = g['RRK_REPORT']
    assert rep['status'] == 'applied', rep
    M = g['RRK_DEBUG_D']
    # ---- compare with the offline table (same mid, smiles)
    R = M.merge(D0, on=['mid', 'smiles'], suffixes=('', '_off'))
    assert len(R) == len(M) == 20 * len(pick), (len(R), len(M))
    diffs = {}
    for f in feats:
        x, y = R[f].values.astype(float), R[f + '_off'].values.astype(float)
        both = np.isfinite(x) & np.isfinite(y)
        nan_mismatch = int((np.isfinite(x) != np.isfinite(y)).sum())
        d = float(np.max(np.abs(x[both] - y[both]) / (1 + np.abs(y[both])))) if both.any() else 0.0
        if d > 1e-4 or nan_mismatch:
            diffs[f] = dict(rel_maxdiff=round(d, 6), nan_mismatch=nan_mismatch)
    glr = [(gl.get(m_, {}).get(s), v) for m_, s, v in zip(R.mid, R.smiles, R.gl)]
    gld = [abs(a - b) for a, b in glr if a is not None and np.isfinite(b)]
    gln = sum((a is None) != (not np.isfinite(b)) for a, b in glr)
    import lightgbm as lgb
    bst = lgb.Booster(model_file=f'{ROOTD}/analysis/rrk/rrk_model.txt')
    p_off = bst.predict(R[[f + '_off' for f in feats]].values.astype(np.float32))
    p_mock = R.rrk.values
    rk_off, rk_mock = [], []
    for mid in pick:
        s = (R.mid == mid).values
        y = R.is_truth.values[s]
        rk_off.append(eb.truth_rank(p_off[s], y)); rk_mock.append(eb.truth_rank(p_mock[s], y))
    new = pd.read_csv(TMP / 'submission.csv', dtype=str)
    tails_ok = all(n.split(';')[20:] == o.split(';')[20:] for n, o in zip(new.smiles, sub.smiles))
    out = dict(molecules=pick, report={k: rep[k] for k in ('status', 'molecules_scored', 'reordered', 'rank1_changed',
                                                          'coverage', 'scorer', 'booster_vs_numpy_maxdiff', 'gl_meta')},
               feature_diffs=diffs, n_feats=len(feats), n_feats_identical=len(feats) - len(diffs),
               gl_maxabs=float(max(gld)) if gld else None, gl_n=len(gld), gl_nan_mismatch=int(gln),
               pred_maxabs=float(np.max(np.abs(p_off - p_mock))),
               truth_rank_offline=rk_off, truth_rank_mock=rk_mock,
               base_truth_rank=[int(D0[(D0.mid == m_) & (D0.is_truth == 1)].base_rank.iloc[0]) for m_ in pick],
               ranks_21_plus_unchanged=tails_ok,
               orig_kept=open(TMP / 'submission_orig.csv').read() == open(TMP / 'submission.csv').read() if not rep['reordered'] else None)
    json.dump(out, open(f'{ROOTD}/work/rrk/mock_report.json', 'w'), indent=1, default=str)
    print(json.dumps(out, indent=1, default=str))


if __name__ == '__main__':
    main()
