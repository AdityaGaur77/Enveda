import json, os
import pandas as pd
R = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
for f in ('big_presence_class3_pool.parquet', 'big_presence_class3_np.parquet', 'big_presence_stage4.json',
          'big_identity_canon.json', 'big_identity_residual.json', 'big_presence_stage3.json'):
    p = os.path.join(R, f)
    print('==', f, os.path.getsize(p))
    if f.endswith('.parquet'):
        d = pd.read_parquet(p)
        print('  rows', len(d), 'cols', list(d.columns))
        print(d.head(3).to_string()[:800])
    else:
        j = json.load(open(p))
        if isinstance(j, dict):
            print('  keys', list(j.keys())[:25])
            for k in list(j.keys())[:6]:
                v = j[k]
                print('   ', k, type(v).__name__, (len(v) if hasattr(v, '__len__') else v))
        else:
            print('  type', type(j).__name__, len(j))
