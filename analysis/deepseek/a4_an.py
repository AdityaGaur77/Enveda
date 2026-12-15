import json, re, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
nb = json.load(open(r"C:\Users\adity\Downloads\Enveda\kaggle\p524\casmi26-p524.ipynb", encoding="utf-8"))
s = "".join(nb["cells"][33]["source"])
i = s.find("qspecs.setdefault")
print(s[i-200:i+400], "\n---")
for m in re.finditer(r"qspecs", s):
    a = max(0, m.start() - 100)
    b = min(len(s), m.end() + 250)
    print("…", s[a:b].replace("\n", " ⏎ ")[:330], "…\n" + "-" * 40)
