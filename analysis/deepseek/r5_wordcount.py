import re
s = open(r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/r5_deep.md", encoding="utf-8").read()
print("words:", len(s.split()))
print("first line:", s.splitlines()[0])
