import pandas as pd, pickle, json, sys
files = ['work/web1208_v69_q.parquet','work/web1208_v69_cands.parquet','work/r5_clean150.parquet',
         'work/r8_tims_queries.parquet','work/r8_tims_held_meta.parquet','work/r8_tims_spectra.parquet',
         'work/big_depth_tims_spectra.parquet','work/r9_san_tims.csv','work/bench_npc_types.csv']
for f in files:
    try:
        if f.endswith('.csv'):
            d = pd.read_csv(f)
        elif f.endswith('.pkl'):
            d = pd.read_pickle(f)
        else:
            d = pd.read_parquet(f)
        print('==', f, getattr(d,'shape',None))
        try: print('cols', list(d.columns))
        except: pass
        print(d.head(2).to_string()[:800])
    except Exception as e:
        print(f, 'ERR', repr(e)[:200])
    print()
