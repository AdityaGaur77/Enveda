import json
for name in ("n1_leakfree_san.json", "n1_leakfree.json"):
    d = json.load(open("analysis/deepseek/work/" + name))
    print(name)
    print(json.dumps(d["diagnostics"], indent=1))
    print()
