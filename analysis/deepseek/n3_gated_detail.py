import sys, numpy as np
sys.path.insert(0, 'analysis/deepseek')
from n3_harness import build, zlist, K
from a_lists import rr, after
D, F = build(); N = len(D)
G = [d for d in D if len(d['L']) > 1 and d['base'][0] - d['base'][1] < 0.2]
print('gated', len(G))
for d in sorted(G, key=lambda x: (x['t'] == 0, x['t'])):
    z = -zlist(F[d['qk']]['hbd'])
    j = int(np.argmax(z[1:min(K + 1, len(z))])) + 1
    fire = z[j] - z[0] > 0
    print(f'{d["qk"]} t={d["t"]:2d} hbd0={F[d["qk"]]["hbd"][0]:.0f} bestj={j:2d} hbdj={F[d["qk"]]["hbd"][j]:.0f} '
          f'margin={z[j]-z[0]:+.2f} fire={fire} gain={after(d,j)-rr(d["t"]):+.3f}')
