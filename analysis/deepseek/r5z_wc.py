import re, sys
t = open(sys.argv[1], encoding="utf-8").read()
print("words:", len(re.findall(r"\S+", t)))
