"""Gate tables from work/extlib/search_q*.parquet (see libsearch.py).
Molecule level for Q1/Q3 = best (by score) over the structure's query spectra, per gate (t, n).
Q2 = spectrum level (each extlib spectrum, own duplicates hidden), restricted to spectra with a same-key reference left."""
import numpy as np, pandas as pd, json
W = 'C:/Users/adity/Downloads/Enveda/work/extlib'
TS = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
NS = range(3, 9)
out = {}


def mol_best(df, sc, n, src='any'):
    c, k = f'{sc}_{src}_{n}', f'{sc}k_{src}_{n}'
    g = df.sort_values(c, ascending=False).drop_duplicates('sid')
    return g[[ 'sid', 'qkey', 'np', 'lib', c, k, 'nsame']].rename(columns={c: 's', k: 'hk'})


for sc in ['cos', 'ent']:
    q1 = pd.read_parquet(f'{W}/search_q1.parquet')
    q3 = pd.read_parquet(f'{W}/search_q3.parquet')
    # Q3 denominator: structures that keep a non-timsTOF reference in window
    has_ref = q3.groupby('sid').nsame.max()
    tab = []
    for n in NS:
        m1 = mol_best(q1, sc, n)
        m3 = mol_best(q3, sc, n); m3 = m3[m3.sid.map(has_ref) > 0]
        for t in TS:
            p1 = m1.s >= t
            p3 = m3.s >= t
            tab.append(dict(n=n, t=t,
                            false_all=p1.mean(), false_np=p1[m1.np].mean(), false_np9=p1[m1.lib == 9].mean(),
                            n_q1=len(m1), n_q1np=int(m1.np.sum()),
                            true_x=(p3 & (m3.hk == m3.qkey)).mean(), wrong_x=(p3 & (m3.hk != m3.qkey)).mean(),
                            n_q3=len(m3)))
    out[f'q13_{sc}'] = tab
    q2 = pd.read_parquet(f'{W}/search_q2.parquet')
    q2 = q2[q2.nsame > 0]
    tab2 = []
    for n in NS:
        c, k = f'{sc}_any_{n}', f'{sc}k_any_{n}'
        for t in TS:
            p = q2[c] >= t
            tab2.append(dict(n=n, t=t, true=(p & (q2[k] == q2.qkey)).mean(), wrong=(p & (q2[k] != q2.qkey)).mean(),
                             true_np=(p & (q2[k] == q2.qkey))[q2.np].mean(), n_q2=len(q2), n_q2np=int(q2.np.sum()),
                             n_q2keys=int(q2.qkey.nunique())))
    out[f'q2_{sc}'] = tab2
    # Q4 visible test: molecule level, extlib hit passes gate and beats the best train hit
    q4 = pd.read_parquet(f'{W}/search_q4.parquet')
    tab4 = []
    for n in NS:
        ce, ct = f'{sc}_ex_{n}', f'{sc}_tr_{n}'
        g = q4.groupby('molecule_id').agg(ex=(ce, 'max'), tr=(ct, 'max'))
        for t in TS:
            tab4.append(dict(n=n, t=t, ex_pass=float((g.ex >= t).mean()), ex_pass_beats_train=float(((g.ex >= t) & (g.ex > g.tr)).mean()),
                             ex_pass_train_fail=float(((g.ex >= t) & (g.tr < t)).mean()), train_pass=float((g.tr >= t).mean()), n_mol=len(g)))
    out[f'q4_{sc}'] = tab4

json.dump(out, open(f'{W}/gate_report.json', 'w'), indent=1)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
for k, v in out.items():
    d = pd.DataFrame(v)
    print('====', k)
    print(d[d.n.isin([3, 4, 6, 8])].round(4).to_string(index=False))
