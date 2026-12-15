"""Locate any artefact that holds the produced 25-lists for all 400 test molecules.

Look for parquet/json/csv with 400 molecule ids and candidate keys.
Also check work/ for the p531s commit run's candidate_audit / experiment_audit.
"""
import pathlib, os, glob, json, collections
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
print('--- runlogs/p531s ---')
d = ROOT / 'analysis' / 'deepseek' / 'work' / 'runlogs' / 'p531s'
if d.exists():
    for f in sorted(d.iterdir()):
        print(f'  {f.stat().st_size/1e3:9.1f} KB  {f.name}')
else:
    print('  MISSING', d)

print('\n--- files containing many test molecule ids ---')
ids = set()
te = pd.read_parquet(ROOT / 'data' / 'test.parquet', columns=['molecule_id'])
ids = set(te.molecule_id.astype(str))
hits = []
for f in glob.glob(str(ROOT / 'analysis' / '**' / '*'), recursive=True):
    if not os.path.isfile(f):
        continue
    try:
        sz = os.path.getsize(f)
    except OSError:
        continue
    if sz > 200_000_000 or sz < 2000:
        continue
    if not f.lower().endswith(('.json', '.csv', '.txt', '.jsonl')):
        continue
    try:
        with open(f, 'r', encoding='utf8', errors='replace') as fh:
            blob = fh.read(4_000_000)
    except Exception:
        continue
    if 'm_' not in blob:
        continue
    n = sum(1 for i in ids if i in blob)
    if n > 50:
        hits.append((n, sz, os.path.relpath(f, ROOT)))
hits.sort(reverse=True)
for n, sz, f in hits[:40]:
    print(f'  {n:>4} ids  {sz/1e3:9.1f} KB  {f}')
print('total:', len(hits))
