"""Inspect the produced submissions: which molecules do they actually cover?"""
import pathlib
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
for p in ('analysis/deepseek/p524_kaggle_out/submission.csv',
          'analysis/deepseek/p524_kaggle_out/submission_reference.csv',
          'analysis/deepseek/p524_kaggle_out/baseline_submission.csv'):
    f = ROOT / p
    if not f.exists():
        print(p, 'MISSING'); continue
    S = pd.read_csv(f)
    print(f'\n=== {p}: {S.shape} cols {list(S.columns)}')
    print(S.head(3).to_string()[:600])
    # count non-CCO
    if 'smiles' in S.columns:
        nreal = S.smiles.map(lambda s: sum(1 for x in str(s).split(';') if x and x != 'CCO'))
        print('  real candidates per row: ', nreal.value_counts().to_dict())
        print('  ids sample:', S.molecule_id.head(5).tolist())
