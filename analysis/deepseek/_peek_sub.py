import pandas as pd
s = pd.read_csv('analysis/uniqpost/runs/commit/submission.csv')
print(s.smiles.iloc[0][:400])
print('---')
print(s.smiles.iloc[12][:400])
print('---')
print(s.smiles.iloc[100][:400])
