import pandas as pd, json, os
R=r"C:\Users\adity\Downloads\Enveda"
for k in range(3):
    p=f"{R}/work/out_v69-fair{k}/rank_rows.parquet"
    if os.path.exists(p):
        d=pd.read_parquet(p)
        print("v69-fair",k, d.shape); print(list(d.columns)); print(d.head(2).to_string()[:1200]); break
for p in ["work/isobench/ice/ice_out.json","work/isobench/bench.json"]:
    pp=os.path.join(R,p)
    try:
        d=json.load(open(pp))
        print("\n",p, type(d).__name__, len(d) if hasattr(d,'__len__') else '')
        if isinstance(d,list): print(" keys0", list(d[0].keys())); print(str(d[0])[:400])
        elif isinstance(d,dict): kk=list(d.keys())[:3]; print(" keys",kk, str(d[kk[0]])[:300] if kk else '')
    except Exception as e: print(p,"ERR",e)
