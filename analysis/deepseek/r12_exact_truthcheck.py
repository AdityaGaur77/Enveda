"""Decisive test: is the exact train-copy structure the TRUTH?

If it is, our pipeline's (44 % accurate) rank-1 picks must coincide with it on those 44 %.
If it is an unrelated compound that merely shares the spectrum record, agreement will be at
the chance level for same-formula structures (near zero for the same InChIKey-14).

Also: compare the exact-copy structure to the pipeline's rank-1 and to the top-25 list, and
report the formula/structure family (synthetic vs natural-product-like).
"""
import pathlib, collections
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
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

def mw(s):
    m = Chem.MolFromSmiles(str(s))
    return None if m is None else Descriptors.ExactMolWt(m)

F = pd.read_parquet(W / 'r12_exact_copies.parquet')
S = pd.read_csv(ROOT / 'analysis' / 'deepseek' / 'p524_kaggle_out' / 'submission.csv')
col = 'smiles'
rank1 = {}
all25 = {}
for _, r in S.iterrows():
    sl = [x for x in str(r[col]).split(';') if x and x != 'CCO']
    rank1[r.molecule_id] = sl[0] if sl else None
    all25[r.molecule_id] = sl

F['copy_smi'] = F.smiles
F['copy_k14_canon'] = [canon14(x) for x in F.copy_smi]
F['r1'] = F.mid.map(rank1)
F['r1_k14_canon'] = [canon14(x) if isinstance(x, str) else None for x in F.r1]
F['r1_match_copy'] = (F.copy_k14_canon == F.r1_k14_canon) & F.r1_k14_canon.notna()
F['copy_in25'] = [any(canon14(x) == k for x in all25[m]) for m, k in zip(F.mid, F.copy_k14_canon)]
F['r1_mw'] = [mw(x) if isinstance(x, str) else None for x in F.r1]
F['copy_mw'] = [mw(x) for x in F.copy_smi]
F['same_formula_r1'] = [abs(a - b) < 0.02 if (a and b) else False for a, b in zip(F.r1_mw, F.copy_mw)]

n = len(F)
print(f'molecules: {n}')
print(f'pipeline rank-1 == exact-copy structure (canonical InChIKey14): {F.r1_match_copy.sum()}/{n} '
      f'= {F.r1_match_copy.mean():.3f}')
print(f'exact-copy structure somewhere in the produced 25-list: {F.copy_in25.sum()}/{n} = {F.copy_in25.mean():.3f}')
print(f'pipeline rank-1 has the SAME NEUTRAL MASS as the copy (<0.02 Da): {F.same_formula_r1.sum()}/{n} '
      f'= {F.same_formula_r1.mean():.3f}')

# what the pipeline actually says vs what the copy says, on a few molecules
print('\n--- examples (copy vs pipeline rank 1) ---')
for _, r in F.head(12).iterrows():
    print(f'  {r.mid}: copy={r.copy_smi[:60]}')
    print(f'      rank1={str(r.r1)[:60]}  match={r.r1_match_copy}')

F.to_parquet(W / 'r12_exact_copies_truthcheck.parquet', index=False)
