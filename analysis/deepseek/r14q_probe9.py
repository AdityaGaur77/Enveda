import pandas as pd, glob, os, json
R = r'C:\Users\adity\Downloads\Enveda'
d = pd.read_csv(os.path.join(R, 'work', 'r12_history.csv'))
print(d.columns.tolist())
m = d[d.name.astype(str).str.contains('p531', case=False, na=False)]
print(len(m))
print(m.to_string(max_colwidth=60)[:5000])
print('=== pending names present?')
for n in ['fl','co3','st','ak','n1','u6','a1','vt','uq','fa','r2b','nx','lo','fl2','ft']:
    hit = d[d.name.astype(str).str.fullmatch(n, case=False, na=False)]
    if len(hit):
        print(n, hit[['name','public','delta','created']].to_string(index=False))
print('=== runlogs p531 dirs')
print([os.path.basename(p) for p in glob.glob(os.path.join(R, 'work', 'runlogs', 'p531*'))])
