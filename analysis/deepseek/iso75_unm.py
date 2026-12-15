import pandas as pd, json
from pathlib import Path
R=Path(r"C:/Users/adity/Downloads/Enveda"); W=R/"analysis/deepseek/work"
f=pd.read_parquet(W/"iso75_feats.parquet")
p=pd.read_parquet(W/"iso75_pairs.parquet")
x=p.merge(f,on=["mid","ship"],suffixes=("","_f"))
for _,r in x.iterrows():
    def fmt(s):
        try:
            cs=json.loads(s)
            return " | ".join(f"n{c['n']} {''.join(c['el'])} att{c['att']}{' R' if c['ring'] else ''}" for c in cs)
        except Exception: return "-"
    print(f"[{r['mid']}] {r['t_formula']} sameF={r['formula_equal']} MCS {r['mcs_exact']}/{r['mcs_any']} "
          f"T={r['tan_morgan']:.2f} ring t[{r['t_ring_sizes']}] i[{r['i_ring_sizes']}] sug {r['t_n_sugar']}/{r['i_n_sugar']} {r['t_sugar_sizes']}/{r['i_sugar_sizes']}")
    print(f"     UN_T {fmt(r['un_t'])}")
    print(f"     UN_I {fmt(r['un_i'])}")
