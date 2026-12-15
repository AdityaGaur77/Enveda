import sys, re
p = "analysis/deepseek/diff1130_raw.txt"
L = open(p, encoding="utf-8").read().split("\n")
a = int(sys.argv[1]); b = int(sys.argv[2])
for i in range(a - 1, min(b, len(L))):
    l = L[i]
    if re.match(r"^\[\s*\d+\] (SAME|CHANGED|NEW)", l) or l.startswith(("      KNOBS", "  summary", "  claimed", "  first md", "  parent", "  hidden", "NOTEBOOK", "  our code")):
        print(i + 1, l[:400])
