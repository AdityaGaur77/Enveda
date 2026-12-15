import re, pathlib
t = pathlib.Path('HANDOFF.md').read_text(encoding='utf-8', errors='replace')
lines = t.splitlines()
print('lines', len(lines))
pat = re.compile(r'\b0\.\d{3}\b')
hits = [(i+1, l.strip()) for i, l in enumerate(lines) if pat.search(l)]
print('hit lines', len(hits))
for n, l in hits:
    print(n, l[:320])
