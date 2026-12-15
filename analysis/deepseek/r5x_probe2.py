import json, os
root=r"C:\Users\adity\Downloads\Enveda"
p=os.path.join(root,r"work\r1bench\bench_npc.json")
with open(p) as f: d=json.load(f)
x=d[0]
print("keys", list(x.keys()))
for k,v in x.items():
    if k=='spectra':
        print(k, "n=",len(v), "keys0=", list(v[0].keys()) if v else None, {kk:vv for kk,vv in v[0].items() if kk not in ('mz','it','inten','peaks')} if v else None)
    elif k=='candidates':
        print(k, "n=", len(v)); print(str(v[:3])[:1500])
    else:
        print(k, str(v)[:200])
# score files
import glob
for p in sorted(glob.glob(os.path.join(root,r"work\r1bench\scores_*.json"))):
    sz=os.path.getsize(p)
    with open(p) as f: s=json.load(f)
    if isinstance(s,dict):
        ks=list(s.keys()); v=s[ks[0]] if ks else None
        print("\n", os.path.basename(p), sz, "dict nkeys", len(ks), "firstkey", ks[0] if ks else None, "valtype", type(v).__name__, str(v)[:250])
    elif isinstance(s,list):
        print("\n", os.path.basename(p), sz, "list", len(s), str(s[0])[:300] if s else "")
