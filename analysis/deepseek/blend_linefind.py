import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
path = sys.argv[1]
pats = sys.argv[2:]
L = open(path, encoding='utf-8', errors='replace').read().splitlines()
for p in pats:
    hits = [(i + 1, l) for i, l in enumerate(L) if p in l]
    print(f'--- {p!r}: {len(hits)} hits')
    for n, l in hits[:6]:
        print(f'  {n}: {l.strip()[:200]}')
