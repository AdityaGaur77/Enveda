import re, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
s = open(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\_a4_up\cell34.py", encoding="utf-8", errors="replace").read()
print(s[:700])
for m in list(re.finditer(r".{50}runner.{80}", s))[:4]:
    print("…", m.group(0).replace("\\n", " | ")[:260], "…")
