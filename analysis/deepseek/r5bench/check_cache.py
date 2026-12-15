import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r5bench_base as B

d = json.load(open(B._KEY_CACHE, encoding='utf-8')) if os.path.isfile(B._KEY_CACHE) else {'f': {}, 'k': {}}
print('cached formulas:', len(d['f']), 'cached keys:', len(d['k']))
bench = B.load_bench()
need = set()
for m in bench:
    for c in m['cands']:
        need.add(c['smiles'])
have = need & set(d['k'])
print('unique cands:', len(need), 'keys cached:', len(have))
missing = need - set(d['k'])
print('missing:', len(missing))
