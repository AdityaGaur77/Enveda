import pandas as pd
R = r'C:\Users\adity\Downloads\Enveda\work\mist_cell_test'
a = pd.read_csv(f'{R}/submission_pre_mist.csv', dtype=str, keep_default_na=False)
b = pd.read_csv(f'{R}/submission.csv', dtype=str, keep_default_na=False)
print('rows', len(a), 'cols', list(a.columns))
L = [x.split(';') for x in a.smiles]
print('list length distribution', pd.Series([len(x) for x in L]).value_counts().sort_index().to_dict())
full = [(i, x) for i, x in enumerate(L) if len(x) >= 2]
print('lists with >=2:', len(full))
ch = sum(1 for i, x in full if a.smiles[i] != b.smiles[i])
r1 = sum(1 for i, x in full if a.smiles[i].split(';')[0] != b.smiles[i].split(';')[0])
print('reordered', ch, 'rank1_changed', r1)
for i, x in full[:6]:
    print(i, len(x), a.smiles[i][:60], '->', b.smiles[i][:60])
