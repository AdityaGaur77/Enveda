import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
L = open('HANDOFF.md', encoding='utf-8', errors='replace').read().splitlines()
print('lines', len(L))
pats = ['switched off', 'rr8full 0.455', 'RR8 was +0.06 offline', '3-5 h on GPU', '3вЂ“5 h',
        'second engine with RRF', 'NOT possible cheaply', 'V8', '0.455 (CLOSED']
for p in pats:
    hits = [(i + 1, l) for i, l in enumerate(L) if p in l]
    print(f'--- {p!r}: {len(hits)}')
    for n, l in hits[:5]:
        print(f'   {n}: {l.strip()[:220]}')
