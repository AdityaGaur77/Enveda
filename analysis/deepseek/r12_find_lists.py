"""Find a produced submission / candidate list that has REAL candidates for all 400 test molecules."""
import pathlib, os, glob
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
cands = []
for pat in ('**/submission*.csv', '**/*final25*', '**/*top25*', '**/*pred*.csv'):
    for f in glob.glob(str(ROOT / pat), recursive=True):
        if 'node_modules' in f or '.git' in f:
            continue
        try:
            sz = os.path.getsize(f)
        except OSError:
            continue
        if sz > 300_000_000:
            continue
        try:
            S = pd.read_csv(f, nrows=500)
        except Exception:
            continue
        if S.shape[1] < 2:
            continue
        col = 'smiles' if 'smiles' in S.columns else S.columns[-1]
        if S[col].dtype != object:
            continue
        nreal = S[col].map(lambda s: sum(1 for x in str(s).split(';') if x and x != 'CCO'))
        full = int((nreal >= 25).sum())
        if full > 100:
            cands.append((full, sz, f))
cands.sort(reverse=True)
for full, sz, f in cands[:25]:
    print(f'{full:>4} rows with >=25 real cands   {sz/1e6:8.2f} MB  {os.path.relpath(f, ROOT)}')
print('total files with >=100 full rows:', len(cands))
