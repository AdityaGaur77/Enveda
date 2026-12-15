import json, sys, glob
import pandas as pd
pd.set_option('display.width', 200)
p = 'work/graft/panel2_report.json'
d = json.load(open(p))
def walk(o, pre='', depth=0):
    if depth > 2:
        print(pre, type(o).__name__, (len(o) if hasattr(o, '__len__') else ''))
        return
    if isinstance(o, dict):
        for k, v in o.items():
            if isinstance(v, (dict, list)):
                print(pre + str(k), type(v).__name__, len(v))
                walk(v, pre + '  ', depth + 1)
            else:
                print(pre + str(k), '=', v)
    elif isinstance(o, list):
        print(pre, 'list len', len(o), 'first:', str(o[0])[:400] if o else None)
walk(d)
print('======')
for f in ['panel2_products_exact5.parquet', 'panel2_products_nov85.parquet', 'panel_products_union.parquet',
          'panel_products_hidden.parquet', 'panel_products_sim.parquet']:
    try:
        df = pd.read_parquet('work/graft/' + f)
        print(f, df.shape)
        print(list(df.columns))
        print(df.head(3).to_string()[:1200])
    except Exception as e:
        print(f, 'ERR', e)
