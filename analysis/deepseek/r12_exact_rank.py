"""Does the 0.531 pipeline already exploit the exact train copy, and is it the truth?

1. Read our produced submission (p524_kaggle_out/submission.csv) and locate the exact-copy
   structure's rank in each of the 25 slots.
2. Compare with the structures the Acanthaceae public table proposes (independent source).
3. Report the split.
"""
import pathlib, collections
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

ROOT = pathlib.Path(__file__).resolve().parents[2]
W = ROOT / 'analysis' / 'deepseek' / 'work'

def ik14(s):
    m = Chem.MolFromSmiles(str(s))
    if m is None:
        return None
    return Chem.MolToInchiKey(m).split('-')[0]

F = pd.read_parquet(W / 'r12_exact_copies.parquet')
print('exact-copy molecules:', len(F))

subs = {
    'p524_out': ROOT / 'analysis' / 'deepseek' / 'p524_kaggle_out' / 'submission.csv',
    'p531s_ref': ROOT / 'analysis' / 'deepseek' / 'p524_kaggle_out' / 'submission_reference.csv',
}
for tag, p in subs.items():
    if not p.exists():
        print(tag, 'MISSING')
        continue
    S = pd.read_csv(p)
    print(f'\n=== {tag}: {S.shape} cols {list(S.columns)}')
    col = 'smiles' if 'smiles' in S.columns else S.columns[-1]
    ranks = []
    keys_by_mid = dict(zip(F.mid, F.key14))
    for _, r in S.iterrows():
        sl = [x for x in str(r[col]).split(';') if x and x != 'CCO']
        keys = [ik14(x) for x in sl]
        hit = None
        tgt = keys_by_mid.get(r.molecule_id)
        for i, k in enumerate(keys):
            if k and k == tgt:
                hit = i + 1
                break
        ranks.append(hit)
    R = np.array([x if x else 99 for x in ranks])
    print(f'  exact-copy structure present in the 25-list: {int((R<99).sum())}/{len(R)}')
    print(f'  at rank 1: {int((R==1).sum())}  rank2: {int((R==2).sum())} rank3-5: {int(((R>=3)&(R<=5)).sum())} '
          f'rank6-25: {int(((R>=6)&(R<99)).sum())} absent: {int((R==99).sum())}')
    F2 = F.copy(); F2['rank'] = R
    F2.to_parquet(W / 'r12_exact_copies_with_rank.parquet', index=False)
    print(F2.rank.value_counts().sort_index().head(30).to_dict())
