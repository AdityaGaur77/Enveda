import re, sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
path, pat = sys.argv[1], sys.argv[2]
lim = int(sys.argv[3]) if len(sys.argv) > 3 else 200
t = open(path, encoding='utf-8', errors='replace').read()
rx = re.compile(pat)
n = 0
for m in rx.finditer(t):
    a = max(0, m.start() - 90)
    b = min(len(t), m.end() + 90)
    print(f'{m.start():7d}: ...{t[a:b].replace(chr(10), " ")}...')
    n += 1
    if n >= lim:
        break
print(f'{n} matches')
