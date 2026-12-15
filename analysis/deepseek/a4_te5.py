import re, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
s = open(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\_a4_up\cell07.py", encoding="utf-8", errors="replace").read()
pats = [r"scope\s*=", r"scope\.update", r"\bte\s*=", r"queries\s*=", r"effective"]
for p in pats:
    ms = list(re.finditer(p, s))
    print("==", p, len(ms))
    for m in ms[:8]:
        a = max(0, m.start() - 150)
        b = min(len(s), m.end() + 250)
        print("   …", s[a:b].replace("\\n", " | ")[:380], "…")
