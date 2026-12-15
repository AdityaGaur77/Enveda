"""T12_WEIGHTS: characterise the only consistent direction (CP-dominant)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import t12w_lib as L

W = Path('analysis/deepseek/work')
SEED = 1214
DRAWS = 2000
ARMS = [
    ('shipped 4', [.48, .22, .16, .14]),
    ('CP-only', [0., 0., 1.0, 0.]),
    ('CP-dominant', [.2, .1, 1.2, .1]),
    ('CP-dominant no V11', [.4, .2, 1.2, 0.]),
    ('CP x2, rest shipped', [.48, .22, 2.0, .14]),
    ('shipped x2', [.96, .44, .32, .28]),
    ('mild CP up', [.45, .20, .40, .10]),
    ('CP+V11', [0., 0., 1.0, .4]),
]
rng = np.random.default_rng(SEED)
D = L.load()
res = {}
for mode in ('san', 'nnpop'):
    recs = [L.prep(d, d['san'] if mode == 'san' else d['nn']) for d in D]
    ship = L.mrr_all(recs, L.SHIP_A)
    fit = np.array([r['h'] == 0 for r in recs])
    rows = []
    for nm, lam in ARMS:
        lam = np.asarray(lam, float)
        d = L.mrr_all(recs, lam) - ship
        sup = np.flatnonzero(lam > 0); tot = lam.sum()
        rd = rng.dirichlet(np.ones(len(sup)), size=DRAWS) * tot
        Dm = np.zeros((DRAWS, 4)); Dm[:, sup] = rd
        jd = np.array([(L.mrr_all(recs, Dm[j]) - ship)[~fit].sum() for j in range(DRAWS)])
        rows.append(dict(name=nm, lam=[round(float(x), 3) for x in lam], units=round(float(d.sum()), 3),
                         fit=round(float(d[fit].sum()), 3), test=round(float(d[~fit].sum()), 3),
                         fix=int((d > 1e-12).sum()), hurt=int((d < -1e-12).sum()),
                         fit_pos=int((d[fit] > 0).sum()), fit_neg=int((d[fit] < 0).sum()),
                         test_pos=int((d[~fit] > 0).sum()), test_neg=int((d[~fit] < 0).sum()),
                         jit95=round(float(np.quantile(jd, .95)), 3),
                         p=round(float((np.sum(jd >= d[~fit].sum() - 1e-12) + 1) / (DRAWS + 1)), 3)))
        print(mode, rows[-1])
    res[mode] = rows
(W / 't12w_cp.json').write_text(json.dumps(res, indent=1))
