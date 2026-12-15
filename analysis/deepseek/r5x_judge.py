"""Judge v69-fair descriptive (secondary only): leader=sub_rank1, challenger=sub_rank2.
Scorers converted to within-mol ranks (lower better): v_rank, e_rank, pc_rank (99=missing), gl, ice.
Pattern = #scorers ranking challenger above leader, among scorers finite for both. W=chal truth, L=leader truth."""
import pandas as pd, numpy as np, collections
R=r"C:/Users/adity/Downloads/Enveda"
rk=pd.concat([pd.read_parquet(f"{R}/work/out_v69-fair{k}/rank_rows.parquet").assign(shard=k) for k in range(3)],ignore_index=True)
rows=[]
for mid,g in rk.groupby("mid"):
    g=g.sort_values("sub_rank")
    if len(g)<2: continue
    L=g.iloc[0]; C=g.iloc[1]
    if int(L.sub_rank)!=1: continue
    agrees=[]
    for col in ["v_rank","e_rank","pc_rank"]:
        lv,cv=L[col],C[col]
        if pd.notna(lv) and pd.notna(cv) and lv<99 and cv<99:
            agrees.append(int(cv<lv))
    for col in ["gl","ice"]:
        lv,cv=L[col],C[col]
        if pd.notna(lv) and pd.notna(cv):
            agrees.append(int(cv>lv))
    if len(agrees)<2: continue
    rows.append(dict(na=sum(agrees),n=len(agrees),W=int(C.is_truth==1),L=int(L.is_truth==1),
                     ice_agree=(int(C.ice>L.ice) if pd.notna(L.ice) and pd.notna(C.ice) else None)))
print(f"judge mols with leader+rank2 and >=2 scorers: {len(rows)}")
g=collections.defaultdict(list)
for r in rows: g[(r["na"],r["n"])].append(r)
for k in sorted(g):
    v=g[k]; W=sum(r["W"] for r in v); Ls=sum(r["L"] for r in v)
    print(f" agree {k[0]}/{k[1]}: n={len(v)} W={W} L={Ls} prec={W/(W+Ls) if W+Ls else float('nan'):.2f}")
g=collections.defaultdict(list)
for r in rows:
    if r["ice_agree"] is not None: g[(r["na"]==r["n"],r["ice_agree"])].append(r)
for k in sorted(g,key=str):
    v=g[k]; W=sum(r["W"] for r in v); Ls=sum(r["L"] for r in v)
    print(f" unanimous={k[0]} ice_agrees={k[1]}: n={len(v)} W={W} L={Ls} prec={W/(W+Ls) if W+Ls else float('nan'):.2f}")
print("leader truth rate", np.mean([r["L"] for r in rows]).round(3), "rank2 truth rate", np.mean([r["W"] for r in rows]).round(3))
