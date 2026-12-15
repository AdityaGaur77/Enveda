import re, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
s = open(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\_a4_cell9_head.txt", encoding="utf-8").read()
i = s.find("b85decode(")
blob_start = i + 11
q = s.find("'", blob_start)
print("first quote after start at", q, "of", len(s))
print(repr(s[-300:]))
