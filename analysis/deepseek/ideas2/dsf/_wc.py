import sys
sys.stdout.reconfigure(encoding="utf-8")
t = open("C:/Users/adity/Downloads/Enveda/analysis/deepseek/ideas2_dsf.md", encoding="utf-8").read()
body = t.split("\n")
print("words", len(t.split()))
print("lines", len(body))
print("line1", repr(body[0]))
