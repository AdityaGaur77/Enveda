import sys
p = "analysis/deepseek/diff1130_raw.txt"
L = open(p, encoding="utf-8").read().split("\n")
for i, l in enumerate(L):
    if l.startswith(("NOTEBOOK ", "IDENTITY", "DIGEST", "KNOB", "STAGE", "--- ")):
        print(i + 1, l[:150])
