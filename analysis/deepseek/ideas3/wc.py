import re, sys
t = open(r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/ideas3_dsv4f.md", encoding="utf-8").read()
words = re.findall(r"\S+", t)
print("words", len(words))
print("first line:", t.splitlines()[0])
