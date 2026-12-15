import io
import sys

p = sys.argv[1]
a = int(sys.argv[2])
b = int(sys.argv[3])
L = io.open(p, encoding="utf-8").read().splitlines()
print("\n".join(L[a:b]))
