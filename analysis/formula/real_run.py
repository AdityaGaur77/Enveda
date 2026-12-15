"""End-to-end run of kaggle/p500/formula_cell.py on the REAL competition data (400 molecules), local dev only.

    python analysis/formula/real_run.py [hybrid|pure|both] [n_molecules]

The incumbent submission.csv is fabricated (25 pseudo-random enveda-180 structures per molecule, a few of them
same-formula): local submission artifacts are scaffolds, so this validates runtime, guards and audit fields, not score.
"""
import json, sys, time, hashlib
from pathlib import Path

import shutil

import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / 'data'
WORK = HERE / 'real_work'
sys.path.insert(0, str(HERE))
import harness as H

rng = np.random.default_rng(0)


def fabricate(n_mol):
    te = pd.read_parquet(DATA / 'test.parquet', columns=['molecule_id'])
    ids = sorted(te.molecule_id.astype(str).unique())[:n_mol]
    tr = pd.read_parquet(DATA / 'train.parquet', columns=['ingest_lib', 'normalized_smiles'],
                         filters=[('ingest_lib', '==', 'enveda-180')])
    pool = np.array(sorted(set(tr.normalized_smiles.astype(str))))
    WORK.mkdir(parents=True, exist_ok=True)
    with open(WORK / 'submission.csv', 'w', encoding='utf-8', newline='') as h:
        h.write('molecule_id,smiles\n')
        for m in ids:
            L = list(rng.choice(pool, 25, replace=False))
            h.write(m + ',' + ';'.join(L) + '\n')
    return ids


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else 'both'
    n_mol = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    ids = fabricate(n_mol)
    orig = (WORK / 'submission.csv').read_bytes()
    shutil.copy(H.FRAG, WORK / 'frag_rescore.py')     # as in a real run: written to ROOT by the _physical cell
    print('fabricated submission for', len(ids), 'molecules,', len(orig), 'bytes')
    for mode in (['hybrid', 'pure', 'lookup'] if which == 'both' else [which]):
        (WORK / 'submission.csv').write_bytes(orig)
        t = time.time()
        src = H.CELL.read_text(encoding='utf-8')
        assert src.count("_FT_MODE = 'hybrid'") == 1
        if mode != 'hybrid':
            src = src.replace("_FT_MODE = 'hybrid'", "_FT_MODE = %r" % mode)
        ns = {'__name__': '__main__', 'ROOT': str(WORK), 'INPUT': str(DATA), 'NB_T0': time.time(),
              'IS_RERUN': True, 'PIPELINE_DONE': True}
        exec(compile(src, str(H.CELL), 'exec'), ns)
        el = time.time() - t
        a = json.loads((WORK / 'formula_audit.json').read_text())
        sub = H.ns_parse((WORK / 'submission.csv').read_bytes())
        assert a['status'].startswith('applied'), a['status']
        from rdkit import Chem
        from rdkit.Chem import rdMolDescriptors as R
        bad = 0
        for m, L in sub.items():
            if len(L) < 1 or len(L) > 25 or len(set(L)) != len(L):
                bad += 1
        per = a['per_molecule']
        acc = [m for m in per if 'formula' in per[m]]
        ch = [m for m in acc if per[m].get('status') == 'changed']
        # every changed list must be single-formula
        one = 0
        for m in ch:
            fs = {R.CalcMolFormula(Chem.MolFromSmiles(s)) for s in sub[m] if Chem.MolFromSmiles(s) is not None}
            one += len(fs) == 1
            assert per[m]['formula'] in fs
        lens = np.array([len(sub[m]) for m in ch]) if ch else np.array([])
        print(f'\n[{mode}] rows={len(sub)} illegal={bad} changed={len(ch)} accepted={a["accepted"]} '
              f'rejected={a["rejected"]} formulas={a["formulas"]} single_formula_lists={one}/{len(ch)} '
              f'dropped={a["n_dropped"]} backfilled={a["n_backfilled"]} empty_guard={a["empty_guard"]} '
              f'rank1_kept={sum(per[m].get("rank1_survived", 0) for m in ch)}')
        print(f'[{mode}] timings {a["timings"]} wall {el:.1f}s; changed-list length '
              f'median {np.median(lens) if len(lens) else 0:.0f} min {lens.min() if len(lens) else 0} '
              f'max {lens.max() if len(lens) else 0}')
        kinds = pd.Series([v.get('status', '?').split(':')[0] for v in per.values()]).value_counts()
        print(f'[{mode}] status counts:', kinds.to_dict())
        if mode == 'lookup':
            d = pd.DataFrame([per[m] for m in acc if 'cos_best_annotation' in per[m]]).astype(
                {'cos_best_annotation': float, 'cos_best_other': float})
            print(f'[lookup] annotation rows median {d.annotation_rows.median():.0f}; '
                  f'cos_best_annotation median {d.cos_best_annotation.median():.3f} '
                  f'>=0.80 {float((d.cos_best_annotation >= 0.8).mean()):.3f} '
                  f'>=0.90 {float((d.cos_best_annotation >= 0.9).mean()):.3f}')
            e = d[d.cos_best_other.notna()]
            print(f'[lookup] cos_best_other median {e.cos_best_other.median():.3f} '
                  f'>=0.80 {float((e.cos_best_other >= 0.8).mean()):.3f} | molecules with no scored candidate '
                  f'{len(d) - len(e)} | n_backfilled total {int(d.n_backfilled.sum())} | lists < 25 '
                  f'{int((d.n_after.astype(int) < 25).sum())}')


if __name__ == '__main__':
    main()
