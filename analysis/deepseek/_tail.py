import sys

p = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
s = open(p, encoding="utf-8", errors="replace").read()
print(s[-n:])
