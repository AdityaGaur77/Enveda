import json, io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
for f in ("c13_c2.json", "c13_c.json", "c13_pex.json"):
    try:
        d = json.load(open("analysis/deepseek/work/" + f, encoding="utf-8"))
    except Exception as e:
        print(f, "ERR", e); continue
    print("=====", f)
    s = json.dumps(d, indent=1)
    print(s[:3000])
    print("... (len %d)" % len(s))
