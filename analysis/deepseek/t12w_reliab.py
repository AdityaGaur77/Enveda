"""T12_WEIGHTS: per-list reliability of the two candidate directions and reach stats."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import t12w_lib as L

W = Path('analysis/deepseek/work')
ARMS = {'CP-heavy': [.4, .4, 1.2, 0.], 'V11=0 renorm': [.56, .256, .184, 0.]}
D = L.load()
out = {'truth_ranks': {}, 'arms': {}}
out['truth_ranks']['san'] = {str(k): v for k, v in
                             __import__('collections').Counter((L.prep(d, d['san'])['tr0'] or 0) for d in D).items()}
for mode in ('san', 'nnpop'):
    recs = [L.prep(d, d['san'] if mode == 'san' else d['nn']) for d in D]
    ship = L.mrr_all(recs, L.SHIP_A)
    h = np.array([r['h'] for r in recs])
    rows = {}
    for nm, lam in ARMS.items():
        d = L.mrr_all(recs, lam) - ship
        f, t = d[h == 0], d[h == 1]
        buckets = {}
        for r, x in zip(recs, d):
            if abs(x) > 1e-12:
                b = '1' if r['tr0'] == 1 else ('2-5' if 2 <= (r['tr0'] or 99) <= 5 else
                                               ('6-25' if 6 <= (r['tr0'] or 99) <= 25 else 'absent'))
                buckets[b] = buckets.get(b, 0) + 1
        rows[nm] = dict(units=round(float(d.sum()), 4), fit=round(float(f.sum()), 4), test=round(float(t.sum()), 4),
                        moved=int((np.abs(d) > 1e-12).sum()), fixed=int((d > 1e-12).sum()),
                        hurt=int((d < -1e-12).sum()), buckets=buckets,
                        fit_pos=int((f > 0).sum()), fit_neg=int((f < 0).sum()),
                        test_pos=int((t > 0).sum()), test_neg=int((t < 0).sum()),
                        n_fixfit=int(((d > 1e-12) & (h == 0)).sum()), n_fixtest=int(((d > 1e-12) & (h == 1)).sum()))
    out['arms'][mode] = rows
    print('==', mode)
    for nm, x in rows.items():
        print(' ', nm, json.dumps(x))
(W / 't12w_reliability.json').write_text(json.dumps(out, indent=1))
