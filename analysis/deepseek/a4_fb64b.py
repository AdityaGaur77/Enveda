import re, sys, base64, lzma, json, hashlib
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
s = open(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\_a4_up\cell07.py", encoding="utf-8", errors="replace").read()
# FROZEN_B64 assignments inside escaped module strings
for m in re.finditer(r"FROZEN_B64", s):
    a = max(0, m.start() - 100)
    b = min(len(s), m.end() + 150)
    print("…", s[a:b].replace("\\n", " | ")[:260], "…")
    print("-" * 60)
