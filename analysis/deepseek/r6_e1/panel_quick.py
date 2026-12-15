"""Quick panel read: deployed-gate behaviour, clean (validation) vs leaked (train) molecules,
best_validation vs final_model checkpoints."""
import pickle
import numpy as np

OUT = r'C:/Users/adity/Downloads/Enveda/analysis/deepseek/r6_e1'


def load(tag):
    with open(f'{OUT}/scores_{tag}.pkl', 'rb') as fh:
        return pickle.load(fh)


def z(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / (v.std() + 1e-9)


def rows_of(mols):
    rows = []
    for m in mols:
        sc = m['scores']
        base = z(sc.mean(axis=0))
        o = np.argsort(-base, kind='stable')
        a, b = int(o[0]), int(o[1])
        ti = next(i for i, c in enumerate(m['cands']) if c['truth'])
        d = sc[:, b] - sc[:, a]
        fires = (len(d) >= 2) and (np.mean(d > 0) >= 2 / 3)
        eff = 0.5 if (fires and ti == b) else (-0.5 if (fires and ti == a) else 0.0)
        rows.append(dict(split=m.get('split', ''), truth_rank=1 if ti == a else (2 if ti == b else 0),
                         fire=fires, eff=eff, d=d, n=len(d)))
    return rows


for tag in ('panel_bv', 'panel_final'):
    mols = load(tag)
    rows = rows_of(mols)
    print(f'===== {tag}: {len(mols)} molecules =====')
    print('split counts:', {s: sum(1 for r in rows if r['split'] == s) for s in ('train', 'validation')})
    print('truth rank dist:', {k: sum(1 for r in rows if r['truth_rank'] == k) for k in (1, 2, 0)})
    for sub in ('all', 'validation', 'train'):
        rr = rows if sub == 'all' else [r for r in rows if r['split'] == sub]
        fired = sum(r['fire'] for r in rr)
        fix = sum(r['eff'] == 0.5 for r in rr)
        brk = sum(r['eff'] == -0.5 for r in rr)
        n2 = sum(r['truth_rank'] == 2 for r in rr)
        n1 = sum(r['truth_rank'] == 1 for r in rr)
        sens = sum(1 for r in rr if r['truth_rank'] == 2 and r['fire']) / n2 if n2 else float('nan')
        ffr = sum(1 for r in rr if r['truth_rank'] == 1 and r['fire']) / n1 if n1 else float('nan')
        print(f'  {sub:11s} n={len(rr):4d} fired={fired:4d} fix/break={fix:3d}/{brk:3d} '
              f'prec={fix/fired if fired else float("nan"):.3f} sens={sens:.3f} ffr={ffr:.3f} '
              f'dMRR={sum(r["eff"] for r in rr)/len(rr):+.5f}')
    # per-spectrum vote quality
    d2 = np.concatenate([r['d'] for r in rows if r['truth_rank'] == 2])
    d1 = np.concatenate([r['d'] for r in rows if r['truth_rank'] == 1])
    print(f'  P(spec vote favours rank2): truth@2 {np.mean(d2 > 0):.3f}  truth@1 {np.mean(d1 > 0):.3f}')
