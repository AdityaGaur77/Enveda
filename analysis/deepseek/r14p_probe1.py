import pandas as pd, os, glob, json

W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
d = pd.read_csv(os.path.join(W, 'bench_npc_types.csv'))
print('bench_npc_types', d.shape)
print(d.columns.tolist())
print(d.head(10).to_string())
print()
for c in d.columns:
    print(c, d[c].dtype, d[c].nunique(), repr(d[c].iloc[0])[:80])

print('\n--- ext dir ---')
for p in glob.glob(r'C:\Users\adity\Downloads\Enveda\ext\*'):
    print(os.path.basename(p), os.path.getsize(p) if os.path.isfile(p) else '<dir>')
