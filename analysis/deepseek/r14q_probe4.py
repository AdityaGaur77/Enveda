import pandas as pd, os

base = r'C:\Users\adity\Downloads\Enveda\work\runlogs'
s = pd.read_csv(os.path.join(base, 'p531s_sub', 'baseline_submission.csv'))
t = pd.read_csv(os.path.join(base, 'p531dpt_sub', 'baseline_submission.csv'))
print(s.shape, t.shape)
print('same ids', (s.molecule_id.values == t.molecule_id.values).all())
x = s.smiles.iloc[0]; y = t.smiles.iloc[0]
print('sep?', x.count('|'), y.count('|'))
lx = x.split('|'); ly = y.split('|')
print('len', len(lx), len(ly))
print('equal', lx == ly)
for i, (a, b) in enumerate(zip(lx, ly)):
    if a != b:
        print(i, 'A', a[:70], ' B', b[:70])
print()
print('--- identical rows:', int((s.smiles == t.smiles).sum()), '/ 400')
r1 = 0; tail = 0; diffrows = []
for i in range(len(s)):
    a = str(s.smiles.iloc[i]).split('|'); b = str(t.smiles.iloc[i]).split('|')
    if a == b:
        continue
    if a[0] != b[0]:
        r1 += 1
    else:
        tail += 1
    diffrows.append((s.molecule_id.iloc[i], a[0] != b[0]))
print('changed rank1 lists:', r1, 'tail-only:', tail)
