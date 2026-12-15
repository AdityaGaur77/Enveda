"""T12_WEIGHTS: real 6-model fusion on the r5 lists that BR_SIG scored with ICE/GL.

Base order = the 25 candidates BR_SIG fed to ICE/GL (the only candidates that have member scores).
Only lists whose truth is inside those 25 are usable; n is reported. Cross-check, not a full price.
"""
import itertools, json, sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import t12w_lib as L
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog('rdApp.*')

W = Path('analysis/deepseek/work')
SEED = 1213
DRAWS = 2000
S6 = np.array([0.25, 0.25, 0.22, 0.10, 0.10, 0.08])   # ICE, GL, V10, V9, CP, V11


def zs(v):
    """gl_fuse._z: ddof=1, missing -> 0, n<2 or sd 0 -> 0."""
    ok = [v_ is not None and np.isfinite(v_) for v_ in v]
    xs = [float(v_) for v_, o in zip(v, ok) if o]
    n = len(xs)
    if n < 2:
        return np.zeros(len(v))
    mu = sum(xs) / n
    sd = np.sqrt(sum((x - mu) ** 2 for x in xs) / (n - 1))
    if not sd > 0:
        return np.zeros(len(v))
    return np.array([((float(v_) - mu) / sd) if o else 0.0 for v_, o in zip(v, ok)])


def main():
    rng = np.random.default_rng(SEED)
    D = {d['qk']: d for d in L.load()}
    ice = json.loads((W / 'brsig_ice_out.json').read_text())
    gl = json.loads((W / 'brsig_gl_out.json').read_text())
    inp = {e['mid']: e['cands'] for e in json.loads((W / 'brsig_gl_in_r5.json').read_text())}
    inp.update({e['mid']: e['cands'] for e in json.loads((W / 'brsig_gl_in_r5x.json').read_text())})
    fc = {}

    def formula(s):
        if s not in fc:
            m = Chem.MolFromSmiles(s)
            fc[s] = rdMolDescriptors.CalcMolFormula(m) if m is not None else None
        return fc[s]

    recs = []
    for qk, d in D.items():
        cand = inp.get(qk)
        if not cand:
            continue
        smi2i = {s: i for i, s in enumerate(d['smi'])}
        if not all(s in smi2i for s in cand):
            continue
        ii = np.array([smi2i[s] for s in cand])
        keys = [d['keys'][i] for i in ii]
        f = [formula(s) for s in cand]
        groups = {}
        for i in range(1, len(cand)):
            groups.setdefault(f[i], []).append(i)
        gs = []
        for g in groups.values():
            if len(g) < 2:
                continue
            idx = np.array(g)
            cols = [zs([ice[qk].get(cand[i]) for i in idx]),
                    zs([gl[qk].get(cand[i]) for i in idx])]
            for m in L.MODELS:
                cols.append(zs([float(d['S'][m][ii[i]]) for i in idx]))
            Z = np.column_stack(cols)
            tpos = None
            if d['tkey'] in keys:
                pos = keys.index(d['tkey'])
                if pos in idx:
                    tpos = int(np.where(idx == pos)[0][0])
            gs.append(dict(slots=idx, zb=zs((1.0 / (np.arange(len(cand)) + 1.0))[idx]), Z=Z, tpos=tpos))
        tr0 = keys.index(d['tkey']) + 1 if d['tkey'] in keys else None
        if tr0 is None:
            continue
        recs.append(dict(qk=qk, h=d['h'], gs=gs, tr0=tr0, n_cand=len(cand)))

    def mrr(lam):
        out = np.zeros(len(recs))
        for j, r in enumerate(recs):
            pos = r['tr0'] - 1
            for g in r['gs']:
                if g['tpos'] is None:
                    continue
                fused = g['zb'] + g['Z'] @ lam
                order = np.argsort(-fused, kind='stable')
                pos = int(g['slots'][int(np.where(order == g['tpos'])[0][0])])
                break
            out[j] = 1.0 / (pos + 1) if pos + 1 <= 25 else 0.0
        return out

    ship = mrr(S6)
    fit = np.array([r['h'] == 0 for r in recs])
    print('lists with truth inside the BR_SIG 25:', len(recs), 'fit', fit.sum(), 'test', (~fit).sum())
    print('movable lists (truth r2-25 in a >=2 group):',
          sum(1 for r in recs if 2 <= r['tr0'] <= 25 and any(g['tpos'] is not None for g in r['gs'])))
    cel = []
    for r in recs:
        v = 1.0 / r['tr0'] if r['tr0'] <= 25 else 0.0
        for g in r['gs']:
            if g['tpos'] is not None:
                v = 1.0 / (int(g['slots'][0]) + 1)
        cel.append(v)
    print('shipped6 MRR', round(float(ship.sum()), 3), 'no fusion (base)',
          round(float(mrr(np.zeros(6)).sum()), 3), 'oracle-within-group ceiling', round(float(sum(cel)), 3))
    arms = [('shipped 6', S6),
            ('V11=0 renorm', np.array([.25, .25, .24, .11, .11, 0.])),
            ('CP-heavy', np.array([.25, .25, .30, .08, .20, 0.])),
            ('equal neural', np.array([.25, .25, .125, .125, .125, .125])),
            ('ICE/GL .5/.5 only', np.array([.5, .5, 0, 0, 0, 0])),
            ('neural only', np.array([0, 0, .54, .25, .12, .09]))]
    out = []
    for nm, lam in arms:
        d = mrr(lam) - ship
        sup = np.flatnonzero(lam > 0)
        tot = lam.sum()
        rd = rng.dirichlet(np.ones(len(sup)), size=DRAWS) * tot
        Dm = np.zeros((DRAWS, 6)); Dm[:, sup] = rd
        jd = np.array([(mrr(Dm[j]) - ship)[~fit].sum() for j in range(DRAWS)])
        out.append(dict(name=nm, lam=[round(float(x), 3) for x in lam], units=round(float(d.sum()), 3),
                        fit=round(float(d[fit].sum()), 3), test=round(float(d[~fit].sum()), 3),
                        fix=int(sum(x > 1e-12 for x in d)), hurt=int(sum(x < -1e-12 for x in d)),
                        jit95=round(float(np.quantile(jd, .95)), 3),
                        p=round(float((np.sum(jd >= d[~fit].sum() - 1e-12) + 1) / (DRAWS + 1)), 3)))
        print(out[-1])
    # fit-selected over a 6-simplex lattice with fixed total 1, step .1 on five free weights
    steps = [i / 10 for i in range(11)]
    pts = [p for p in itertools.product(steps, repeat=5) if sum(p) <= 1 + 1e-9]
    G = np.array([(*p, round(1 - sum(p), 4)) for p in pts])
    M = np.vstack([mrr(g) for g in G]) - ship[None, :]
    i = int(np.argmax(M[:, fit].sum(1)))
    proc = []
    for _ in range(100):
        rl = rng.dirichlet(np.ones(6), size=100)
        RM = np.vstack([mrr(lam) for lam in rl]) - ship[None, :]
        k = int(np.argmax(RM[:, fit].sum(1)))
        proc.append(RM[k, ~fit].sum())
    proc = np.asarray(proc)
    print('grid', len(G), 'best-fit', np.round(G[i], 3), 'fit', round(M[i, fit].sum(), 3),
          'test', round(M[i, ~fit].sum(), 3), '| random-fit-selected test mean', round(proc.mean(), 3),
          'p95', round(float(np.quantile(proc, .95)), 3),
          'p', round(float((np.sum(proc >= M[i, ~fit].sum() - 1e-12) + 1) / (len(proc) + 1)), 3))
    (W / 't12w_six.json').write_text(json.dumps(dict(arms=out, n=len(recs), n_fit=int(fit.sum()),
                                                    n_test=int((~fit).sum()), grid_n=len(G),
                                                    best=dict(lam=G[i].tolist(), fit=float(M[i, fit].sum()),
                                                              test=float(M[i, ~fit].sum())),
                                                    proc_mean=float(proc.mean()),
                                                    proc_p95=float(np.quantile(proc, .95))), indent=1))


if __name__ == '__main__':
    main()
