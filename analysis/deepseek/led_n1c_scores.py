import json, numpy as np
E = json.load(open('analysis/deepseek/led_n1c_edges.json'))
v = np.array(sorted(E['edges'].values()))
print('n', len(v))
print('quantiles', {q: round(float(np.quantile(v, q)), 3) for q in (0, .1, .25, .5, .75, .9, 1)})
for th in (0.60, 0.70, 0.80, 0.85, 0.90, 0.95):
    print(f'edges >= {th}: {int((v >= th).sum())}')
