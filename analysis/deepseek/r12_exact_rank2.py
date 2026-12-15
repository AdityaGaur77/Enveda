"""Do the copy structures reach the pipeline's 25-lists? Use the most recent full submissions."""
import pathlib, glob, os, collections
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
TE = rdMolStandardize.TautomerEnumerator()

ROOT = pathlib.Path(__file__).resolve().parents[2]
W = ROOT / 'analysis' / 'deepseek' / 'work'

def canon14(s):
    m = Chem.MolFromSmiles(str(s))
    if m is None:
        return None
    try:
        return Chem.MolToInchiKey(TE.Canonicalize(m))[:14]
    except Exception:
        return Chem.MolToInchiKey(m)[:14]

F = pd.read_parquet(W / 'r12_exact_copies.parquet')
copy14 = dict(zip(F.mid, F.key14))
copy_smi = dict(zip(F.mid, F.smiles))

SUBS = [
    'analysis/uniqpost/runs/commit/submission.csv',
    'analysis/selfcal/work/npl05c_live/submission.csv',
    'analysis/probes/work/run_vt_rerun_novt/submission.csv',
    'analysis/probes/work/run_pool_rerun/submission.csv',
    'analysis/negmode/work/submission.csv',
]
for rel in SUBS:
    f = ROOT / rel
    if not f.exists():
        print(rel, 'MISSING'); continue
    S = pd.read_csv(f)
    col = 'smiles'
    nreal, ranks, r1 = [], [], {}
    for _, r in S.iterrows():
        sl = [x for x in str(r[col]).split(';') if x and x != 'CCO']
        nreal.append(len(sl))
        r1[r.molecule_id] = sl[0] if sl else None
        hit = None
        tgt = copy14.get(r.molecule_id)
        for i, x in enumerate(sl):
            if tgt and canon14(x) == tgt:
                hit = i + 1
                break
        ranks.append(hit if hit else 99)
    R = np.array(ranks)
    print(f'\n=== {rel}')
    print('  candidates/row:', collections.Counter(nreal).most_common(4))
    print(f'  copy structure in 25-list: {int((R<99).sum())}/400; rank1 {int((R==1).sum())} '
          f'r2-5 {int(((R>=2)&(R<=5)).sum())} r6-25 {int(((R>=6)&(R<99)).sum())} absent {int((R==99).sum())}')
    # agreement of pipeline rank1 with copy
    agree = 0
    for m, x in r1.items():
        if x and copy14.get(m) and canon14(x) == copy14[m]:
            agree += 1
    print(f'  pipeline rank-1 == copy: {agree}/400')
    print('  sample rank1 vs copy:')
    shown = 0
    for m, x in list(r1.items()):
        if shown >= 4:
            break
        if x:
            print(f'    {m}: r1={x[:55]}')
            print(f'        copy={copy_smi[m][:55]}')
            shown += 1
