import json, collections
d = json.load(open('analysis/deepseek/work/an_slots_score_warm.json', encoding='utf-8'))
rows = d['rows']
print('n', d['n'], len(rows))
print(collections.Counter(r['status'] for r in rows))
ok = [r for r in rows if r['status'] == 'ok']
r = ok[0]
print(sorted(r.keys()))
print({k: v for k, v in r.items() if k != 'top'})
print('top40 len', len(r['top']), 'first3:', [(t['smiles'][:40], round(t['score'], 3)) for t in r['top'][:3]])
# how many have >=2 tier candidates and base lists
n_top40 = sum(len(r['top']) for r in ok)
print('mean top40', n_top40 / len(ok))
print('n_new distribution', collections.Counter(r['n_new'] for r in ok))
print('n_cand quantiles', sorted(r['n_cand'] for r in ok)[::len(ok)//10])
