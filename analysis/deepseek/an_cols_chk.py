import pandas as pd

t = pd.read_csv('analysis/deepseek/work/an_cols_scan.csv')
z = t[t.col.str.startswith('f_')].copy()
print('zg cols', len(z), 'constant', int(z['const'].sum()), 'varying', int((~z['const']).sum()))
print(z[~z['const']].sort_values('acc_h1', ascending=False)[
    ['col', 'acc_h0', 'acc_h1', 'const']].head(5).to_string(index=False))
print('passers', t.loc[t['pass'], 'col'].tolist())
print('max varying h0', round(float(z[~z['const']].acc_h0.max()), 3),
      'max varying h1', round(float(z[~z['const']].acc_h1.max()), 3))
d = z[z.col == 'f_derivation__dp_min_steps'].iloc[0]
print('dp_min_steps', round(d.acc_h0, 3), round(d.acc_h1, 3))
