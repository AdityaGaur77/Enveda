import pandas as pd
t = pd.read_parquet('data/test.parquet', columns=['molecule_id', 'precursor_mz', 'adduct'])
m = t.groupby('molecule_id').precursor_mz.median()
print('mids', len(m), 'mz min %.2f median %.2f max %.2f' % (m.min(), m.median(), m.max()))
print('mids above 1200:', int((m > 1200).sum()), 'above 2000:', int((m > 2000).sum()))
