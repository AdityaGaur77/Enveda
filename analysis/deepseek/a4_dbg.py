import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
s = open(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\_a4_cell9_head.txt", encoding="utf-8").read()
i = s.find("b85decode")
print(repr(s[i - 20 : i + 80]))
# quote style around the blob
import re
m = re.search(r"b85decode\((.)", s)
print("quote char:", repr(m.group(1)) if m else None)
