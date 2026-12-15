import json, os, glob
root=r"C:\Users\adity\Downloads\Enveda"
def peek(p, n=2):
    try:
        sz=os.path.getsize(p)
        with open(p) as f:
            d=json.load(f)
    except Exception as e:
        print(p, "ERR", e); return
    print("\n===", p, sz)
    if isinstance(d, dict):
        print(" dict keys:", list(d.keys())[:20])
        for k in list(d.keys())[:3]:
            v=d[k]
            print("  ", k, type(v).__name__, (list(v.keys())[:15] if isinstance(v,dict) else str(v)[:300]))
    elif isinstance(d, list):
        print(" list len", len(d))
        for x in d[:n]: print("  ", str(x)[:600])
for p in [r"work\r1bench\bench_npc.json", r"work\r1bench\bench.json"]:
    peek(os.path.join(root,p))
