"""Count real words (tokens containing at least one letter or digit) in an_popiso.md."""
import re

txt = open(r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/an_popiso.md", encoding="utf-8").read()
toks = txt.split()
real = [t for t in toks if re.search(r"[A-Za-z0-9]", t)]
print("wc tokens:", len(toks), "| alphanumeric tokens:", len(real))
