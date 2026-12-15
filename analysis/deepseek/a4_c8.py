import re, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
s = open(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\_a4_up\cell08.py", encoding="utf-8", errors="replace").read()
for m in re.finditer(r"FROZEN[^=]*=|FROZEN", s):
    a = max(0, m.start() - 80)
    b = min(len(s), m.end() + 220)
    print("…", s[a:b].replace("\\n", " | ")[:300], "…")
    print("-" * 50)
