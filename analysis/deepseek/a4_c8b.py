import re, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
s = open(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\_a4_up\cell08.py", encoding="utf-8", errors="replace").read()
i = s.find("global FROZEN")
print(s[max(0, i - 400): i + 1400].replace("\\n", "\n")[:2200])
