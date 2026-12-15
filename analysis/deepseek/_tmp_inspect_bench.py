import json

with open('work/r1bench/bench_npc.json', encoding='utf-8') as f:
    data = json.load(f)
print('n molecules', len(data))
m = data[0]
print('mol keys', sorted(m.keys()))
print('spectra keys', sorted(m['spectra'][0].keys()))
c = m['cands'][0]
print('cand keys', sorted(c.keys()))
print('n cands per mol sample', [len(x['cands']) for x in data[:10]])
print('n spectra per mol sample', [len(x['spectra']) for x in data[:10]])
print('adducts', sorted({s.get('adduct') for x in data[:50] for s in x['spectra']}))
print('modes', sorted({s.get('mode') for x in data[:50] for s in x['spectra']}))
EOF = None
