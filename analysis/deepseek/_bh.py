import sys, io, pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
R = r'C:\Users\adity\Downloads\Enveda'
for f in ['bench_hard_mols.parquet', 'baseline_ranks.parquet']:
    d = pd.read_parquet(R + r'\work\hardbench\\' + f)
    print('==', f, d.shape, list(d.columns)[:20])
    print(d.head(2).to_string()[:600])
C = pd.read_parquet(R + r'\work\hardbench\bench_hard.parquet')
print('\nbench cols', list(C.columns))
print('mids', C.mid.nunique() if 'mid' in C else 'no mid')
