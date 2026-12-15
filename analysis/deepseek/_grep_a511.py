import json, re, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
p = r'C:\Users\adity\Downloads\Enveda\kaggle\a511-nist\casmi26-a511-nist.ipynb'
nb = json.load(open(p, encoding='utf-8'))
pats = [
    r'tautomer', r'TautomerEnumerator', r'dedupe', r'dedup', r'ik14', r'inchikey', r'InChIKey',
    r'first block', r'\bkey14\b', r'scorer_key', r'MolToInchiKey', r'CanonicalizeTautomer', r'seen', r'distinct',
]
rx = re.compile('|'.join(pats), re.I)
print("cells:", len(nb.get('cells', [])))
for i, cell in enumerate(nb.get('cells', [])):
    src = ''.join(cell.get('source', []))
    lines = src.split('\n')
    hits = [f"{j+1}: {ln.strip()}" for j, ln in enumerate(lines) if rx.search(ln)]
    if hits:
        print(f"\n=== cell {i} [{cell.get('cell_type')}] ({len(lines)} lines) ===")
        for h in hits[:60]:
            print("  ", h[:200])
        if len(hits) > 60:
            print(f"   ... {len(hits)-60} more hits")
