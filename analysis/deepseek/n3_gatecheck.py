import sys, numpy as np, collections
sys.path.insert(0, 'analysis/deepseek')
from n3_harness import build, zlist, halves
from a_lists import rr, after
D, F = build(); N = len(D); h = halves(D)
idx = {d['qk']: i for i, d in enumerate(D)}
for eps in (0.1, 0.15, 0.2, 0.3, 0.5, 1.0):
    G = [d for d in D if len(d['L']) > 1 and d['base'][0] - d['base'][1] < eps]
    ts = collections.Counter(d['t'] for d in G)
    # swap all gated 1<->2
    g = sum(after(d, 1) - rr(d['t']) for d in G) / N
    print(f'eps {eps:<4} gated {len(G):3d} t-dist {dict(sorted(ts.items()))}  swap-all-12 gain {g:+.4f}')
print('\nAll 116 t-dist', dict(sorted(collections.Counter(d["t"] for d in D).items())))
# among the 3 near-tie rank2 lists, where does hbd point?
G = [d for d in D if len(d['L']) > 1 and d['base'][0] - d['base'][1] < 0.2]
for d in G:
    if d['t'] == 2:
        f = F[d['qk']]
        print(d['qk'], 'hbd', f['hbd'][0], f['hbd'][1], 'rot', f['rot'][0], f['rot'][1],
              'pop', round(f['pop'][0],2), round(f['pop'][1],2), 'nn', round(d['nn'][0],2), round(d['nn'][1],2))
