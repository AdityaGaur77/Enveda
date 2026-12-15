import json, os
p = 'work/p524_out/eng_lists.json'
print('size', os.path.getsize(p))
d = json.load(open(p, encoding='utf-8'))
print(type(d), len(d))
ks = list(d)[:3]
print('keys', ks)
for k in ks:
    print('---', k, type(d[k]))
    print(json.dumps(d[k])[:800])
for name in ['candidate_audit.json', 'experiment_audit.json', 'evidence-diagnostics.json']:
    q = os.path.join('work/p524_out', name)
    if os.path.exists(q):
        print('==', name, os.path.getsize(q))
        x = json.load(open(q, encoding='utf-8'))
        print(type(x), (list(x)[:8] if isinstance(x, dict) else len(x)))
