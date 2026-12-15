import re, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
s = open(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\_a4_cell9_head.txt", encoding="utf-8").read()
for m in re.finditer(r"b85decode\(", s):
    i = m.start()
    print(i, repr(s[i : i + 40]))
print("total len", len(s))
