import json, io, sys, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
p = "research/r1213/ft/eval_tnp1.json"
d = json.load(open(p, encoding="utf-8"))
s = json.dumps(d, indent=1)
print(s[:2600])
print("... len", len(s))
