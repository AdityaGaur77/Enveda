import pathlib, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
p = pathlib.Path(sys.argv[1])
tot = 0
for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
    n = len(line.split())
    tot += n
    print(f"{i:3d} {n:4d} | {line[:150]}")
print("TOTAL", tot)
