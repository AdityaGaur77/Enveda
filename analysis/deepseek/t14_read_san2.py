import json, io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
d = json.load(open("analysis/deepseek/work/n1_leakfree_san.json", encoding="utf-8"))
res = d["results"]
print(type(res), len(res))
for r in res:
    if isinstance(r, dict):
        keys = list(r.keys())
        name = r.get("name") or r.get("arm") or r.get("variant") or keys[:4]
        small = {k: r[k] for k in r if not isinstance(r[k], (list, dict))}
        print(name, "->", json.dumps(small)[:600])
