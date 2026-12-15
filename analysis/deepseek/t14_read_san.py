import json, io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
d = json.load(open("analysis/deepseek/work/n1_leakfree_san.json", encoding="utf-8"))
def walk(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            walk(v, path + "/" + str(k))
    elif isinstance(o, list):
        print(path, "-> list len", len(o))
        for i, v in enumerate(o[:3]):
            walk(v, path + f"[{i}]")
    else:
        print(path, "=", o)
top = {k: (v if not isinstance(v, (dict, list)) else type(v).__name__) for k, v in d.items()}
print(json.dumps(top, indent=1))
for k, v in d.items():
    if isinstance(v, dict) and any(s in k.lower() for s in ("fire", "arm", "increment", "ledger", "r2", "isv", "weak")):
        print("=== ", k)
        print(json.dumps(v, indent=1)[:4000])
