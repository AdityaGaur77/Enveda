import json, sys
from collections import Counter
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
for p in sys.argv[1:]:
    d = json.loads(open(p, encoding='utf-8').read())
    pos = Counter()
    n = 0
    for m in d:
        cs = m['cands']
        t = [i for i, c in enumerate(cs) if c['truth']]
        if not t:
            continue
        n += 1
        pos[min(t[0], 10)] += 1
    print(p, 'n', n, 'truth index (cap 10):', sorted(pos.items()))
    print('   cand keys', list(d[0]['cands'][0]))
