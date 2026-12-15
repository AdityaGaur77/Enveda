import pandas as pd
for f in ['r5_spectra.parquet','r5_queries2.parquet','r5_extra_queries.parquet','r8_tims_queries.parquet','r8_tims_spectra.parquet','r8_tims_held_meta.parquet','r5_clean150.parquet']:
    try:
        d = pd.read_parquet('analysis/deepseek/work/' + f)
        print(f, d.shape, list(d.columns))
        print(d.head(2).to_dict('records'))
        print()
    except Exception as e:
        print(f, 'ERR', repr(e))
