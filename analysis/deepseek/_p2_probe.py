import os, json
import pandas as pd
R = r'C:\Users\adity\Downloads\Enveda'
files = ['work/hardbench/bench_hard.parquet','work/hardbench/bench_hard_mols.parquet',
         'work/hardbench/bench_hard_spec.parquet','work/hardbench/bench_hard_spectra.parquet',
         'analysis/deepseek/work/big_presence_stage1_mols.parquet',
         'analysis/deepseek/work/big_presence_stage2_mols.parquet',
         'work/siteloc/baseline.parquet']
for f in files:
    p = os.path.join(R, f)
    if not os.path.exists(p):
        print('MISSING', f); continue
    d = pd.read_parquet(p)
    print('==', f, 'rows', len(d), 'cols', list(d.columns))
    print(d.head(3).to_string()[:1500])
    print()
