import os
import pandas as pd
R = r'C:\Users\adity\Downloads\Enveda'
ex = set(x.strip() for x in open(os.path.join(R, 'work', 'mist_ft_ds', 'excluded_ik14.txt')) if x.strip())
M = pd.read_parquet(os.path.join(R, 'work', 'hardbench', 'bench_hard_mols.parquet'))
keys = set(M['key'].astype(str)) | set(M['sanpier_key'].astype(str))
print('excluded', len(ex), 'bench keys', len(keys), 'in excluded', len(keys & ex), 'missing', len(keys - ex))
