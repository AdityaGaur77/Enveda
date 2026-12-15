import sys

path = sys.argv[1]
if ":" in sys.argv[2]:
    a, b = (int(x) for x in sys.argv[2].split(":"))
else:
    a, b = int(sys.argv[2]), int(sys.argv[3])
lines = open(path, encoding="utf-8").read().splitlines()
for i in range(a - 1, min(b, len(lines))):
    print(f"{i+1}: {lines[i]}")
