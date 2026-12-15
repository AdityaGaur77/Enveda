import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r5bench_base as B

bench = B.load_bench()
sc, gl, ftA = B.load_signals()
print('sc mids:', len(sc))
npc_mids = {m['mid'] for m in bench}
print('bench mids in sc:', sum(m in sc for m in npc_mids), '/', len(npc_mids))
m0 = bench[0]['mid']
inner = sc.get(m0) or {}
print('m0:', m0, 'inner n:', len(inner))
smis = {c['smiles'] for c in bench[0]['cands']}
hit_smiles = sum(k in smis for k in inner)
print('inner keys matching cand smiles:', hit_smiles, '/', len(inner))
hit_key = sum(k == bench[0]['key'] for k in inner)
print('inner keys equal truth key14:', hit_key)
items = list(inner.items())[:3]
print('sample:', [(k[:60], v) for k, v in items])
# maybe keyed by key14 of each cand?
formula, key = B.chem()
key14 = {key(c['smiles']): c['smiles'] for c in bench[0]['cands']}
hit14 = sum(k in key14 for k in inner)
print('inner keys matching cand key14:', hit14, '/', len(inner))
# truth vector check
tv = inner.get(bench[0]['key'])
print('truth-key vector:', tv)
