import json
import numpy as np
d = json.load(open('analysis/deepseek/work/an_hedge_a_warm.json', encoding='utf-8'))
rows = d['rows']
r = np.array([x['truth_rank'] for x in rows], float)
print('n', len(rows))
print('shipped: top1', float((r == 1).mean()), 'top5', float(((r >= 1) & (r <= 5)).mean()),
      'mrr5', float(np.where((r >= 1) & (r <= 5), 1 / (2 * np.maximum(r, 1)), 0).mean()),
      'mrr25', float(np.where((r >= 1) & (r <= 25), 1 / np.maximum(r, 1), 0).mean()),
      'absent(>25)', int((r == 0).sum()))
print('an_var shipped target: top1 0.02 top5 0.47 mrr5 0.10667 (mrr25 n/a)')
nn = [x['n_new'] for x in rows]
import collections
print('n_new dist', collections.Counter(nn))
# tan(r1,r2) quick view via reps handled in eval; here just confirm kinds align with n_new
bad = [x['key'] for x in rows if (x['kinds'][:6].count('new')) != min(x['n_new'], 3)]
print('kind mismatch rows', len(bad))
