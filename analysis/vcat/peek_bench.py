import io, sys, os, glob
import pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
pd.set_option('display.width', 220)
pd.set_option('display.max_columns', 60)

for p in [r'C:\Users\adity\Downloads\Enveda\work\hardbench\baseline_ranks.parquet',
          r'C:\Users\adity\Downloads\Enveda\work\panel\panel_fpnet.parquet',
          r'C:\Users\adity\Downloads\Enveda\work\panel\panel_A.parquet',
          r'C:\Users\adity\Downloads\Enveda\work\hardbench\bench_hard.parquet']:
    print('=' * 20, os.path.basename(p), os.path.getsize(p) // 1024, 'KB')
    try:
        df = pd.read_parquet(p)
    except Exception as e:
        print('  ERR', e); continue
    print('  shape', df.shape)
    print('  cols', df.columns.tolist())
    print(df.head(3).to_string()[:900])
