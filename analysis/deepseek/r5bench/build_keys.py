"""One-off: build the tautomer-canonical InChIKey14 cache for every bench_npc candidate (+ judge cands)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r5bench_base as B

bench = B.load_bench()
need = set()
for m in bench:
    for c in m['cands']:
        need.add(c['smiles'])

# judge candidates too (for the secondary instrument)
import pandas as pd
try:
    meta = pd.read_parquet(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'judge_meta.parquet'))
    need |= set(meta.smiles.astype(str))
except Exception:
    pass
print('total unique smiles:', len(need), flush=True)

formula, key = B.chem()
todo = sorted(need)
n0 = len(B._KEY_CACHE and __import__('json').load(open(B._KEY_CACHE, encoding='utf-8'))['k'] if os.path.isfile(B._KEY_CACHE) else {})
print('already cached:', n0, flush=True)
for i, s in enumerate(todo):
    key(s)
    formula(s)
    if (i + 1) % 1000 == 0:
        B._CHEM and None
        import json as _j
        _d = _j.load(open(B._KEY_CACHE, encoding='utf-8')) if os.path.isfile(B._KEY_CACHE) else {'f': {}, 'k': {}}
        print(f'{i+1}/{len(todo)} keys now cached: {len(_d["k"])}', flush=True)
B.chem()
import r5bench_base as _B
_B.chem()
# force a final save
kc_formula, kc_key = B.chem()
for s in todo:
    kc_key(s)
import json as _j
_d = _j.load(open(B._KEY_CACHE, encoding='utf-8'))
print('DONE. keys cached:', len(_d['k']), flush=True)
