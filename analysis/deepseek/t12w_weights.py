"""T12_WEIGHTS: refit the e160 fusion weights on r5 clean, fit/test halves, jitter control."""
import hashlib, itertools, json, pickle, time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog('rdApp.*')
W = Path('analysis/deepseek/work')
ROOT = Path('.')
MODELS = ('v10', 'v9', 'cp', 'v11')
SHIP_A = np.array([0.48, 0.22, 0.16, 0.14])          # e160 4-model (no ICE/GL)
SHIP_5 = np.array([0.26, 0.14, 0.14, 0.12])          # e160 5-model neural part (ICE-or-GL slot .34 unseen)
SHIP_6 = np.array([0.22, 0.10, 0.10, 0.08])          # e160 6-model neural part (ICE+GL slots .50 unseen)
SEED = 1212
DRAWS = 2000


def half(qk):
    return int(hashlib.md5(qk.encode()).hexdigest(), 16) % 2


def z(v):
    v = np.asarray(v, float)
    m, s = np.nanmean(v), np.nanstd(v)
    return (v - m) / s if s > 0 else np.zeros(len(v))


def load():
    clean = pd.read_parquet(W / 'r5_clean150.parquet')
    hold = set((ROOT / 'research/r1213/ft/hold_keys.txt').read_text().split())
    qks = sorted(set(clean.key.astype(str)) & hold)
    truth = dict(zip(clean.key.astype(str), clean.truth_skey.astype(str)))
    rows = {str(r['qk']): r for r in pickle.load(open(W / 'r5_scores_300.pkl', 'rb'))['rows']
            if str(r['qk']) in qks}
    rows.update({str(r['qk']): r for r in pickle.load(open(W / 'r5_scores_1000.pkl', 'rb'))['rows']
                 if str(r['qk']) in qks})
    assert set(rows) == set(qks), (len(rows), len(qks))
    pop_df = pd.read_parquet(W / 'r5_pool_cands2_all.parquet', columns=['qk', 'skey', 'pop'])
    pop_df = pop_df[pop_df.qk.astype(str).isin(qks)]
    pop = {(str(a), str(b)): float(c) for a, b, c in zip(pop_df.qk, pop_df.skey, pop_df['pop'])}
    sp = pd.read_parquet(W / 'r5_spectra.parquet')
    sp = sp[sp.key.astype(str).isin(qks)]
    mh = {str(k): bool(g.adduct.astype(str).eq('[M+H]+').any()) for k, g in sp.groupby('key')}
    weak = {str(k): bool(set(g.pol.astype(str).str.lower()) <= {'positive', 'pos', '+'}) for k, g in sp.groupby('key')}
    te = rdMolStandardize.TautomerEnumerator()
    fc, kc = {}, {}

    def formula(s):
        if s not in fc:
            m = Chem.MolFromSmiles(s) if s else None
            fc[s] = rdMolDescriptors.CalcMolFormula(m) if m is not None else None
        return fc[s]

    def mkey(s):
        if s not in kc:
            m = Chem.MolFromSmiles(s) if s else None
            kc[s] = Chem.MolToInchiKey(te.Canonicalize(m))[:14] if m is not None else None
        return kc[s]

    out = []
    for qk in qks:
        r = rows[qk]
        nn = sum(SHIP_A[i] * z(r[m]) for i, m in enumerate(MODELS))
        pv = np.array([pop.get((qk, str(k)), np.nan) for k in r['keys']], float)
        pv = np.where(np.isfinite(pv), pv, np.nanmin(pv) if np.isfinite(pv).any() else 0.0)
        san = z(r['san'])
        out.append(dict(qk=qk, h=half(qk), keys=[str(k) for k in r['keys']],
                        smi=[str(s) for s in r['smiles']], tkey=truth[qk],
                        S={m: np.asarray(r[m], float) for m in MODELS},
                        san=san, nn=nn + 0.25 * z(pv), mh=mh.get(qk, False), weak=weak.get(qk, False),
                        formula=[formula(str(s)) for s in r['smiles']],
                        mkey=[mkey(str(s)) for s in r['smiles']]))
    return out


def prep(d, base):
    """Top-25 slots, formula groups inside ranks 2-25, base prior and z-matrices per group."""
    o = np.argsort(-base, kind='stable')[:25]
    smi = [d['smi'][i] for i in o]
    f = [d['formula'][i] for i in o]
    groups = {}
    for i in range(1, len(smi)):          # rank 1 is locked by FUSE_KEEP1
        groups.setdefault(f[i], []).append(i)
    gs = []
    for g in groups.values():
        if len(g) < 2:
            continue
        idx = np.array(g)                       # ascending positions = the slots
        zb = z(1.0 / (idx + 1.0))
        Zg = np.column_stack([z(d['S'][m][o][idx]) for m in MODELS])
        tk = d['tkey']
        tpos = None
        if tk in [d['keys'][i] for i in o]:
            pos = [d['keys'][i] for i in o].index(tk)
            if pos in idx:
                tpos = int(np.where(idx == pos)[0][0])
        gs.append(dict(slots=idx, zb=zb, Zg=Zg, tpos=tpos))
    truth_rank0 = None
    if d['tkey'] in [d['keys'][i] for i in o]:
        truth_rank0 = [d['keys'][i] for i in o].index(d['tkey']) + 1
    return dict(smi=smi, o=o, gs=gs, tr0=truth_rank0)


def iu(lam):
    return np.asarray(lam, float)


def mrr_one(rec, lam):
    """MRR for one list: rerank each formula group, truth rank; returns (rr, truth_rank_after)."""
    tr = rec['tr0']
    if tr is None:
        return 0.0, 0
    newpos = tr - 1
    for g in rec['gs']:
        if g['tpos'] is None:
            continue
        fused = g['zb'] + g['Zg'] @ iu(lam)
        order = np.argsort(-fused, kind='stable')      # index into group
        slot_of_truth = int(np.where(order == g['tpos'])[0][0])
        newpos = int(g['slots'][slot_of_truth])
        break                                          # truth lies in exactly one group
    r = newpos + 1
    return (1.0 / r if r <= 25 else 0.0), r


def mrr_all(recs, lam):
    v = np.array([mrr_one(r, lam)[0] for r in recs])
    return v


def grid():
    lams = []
    steps = [0, .05, .1, .15, .2, .25, .3, .35, .4, .45, .5, .55, .6, .65, .7, .75, .8, .85, .9, .95, 1.0]
    # simplex lattice with step .05 on 4 weights, scaled by t
    pts = [p for p in itertools.product(steps, repeat=3) if p[0] + p[1] + p[2] <= 1.0 + 1e-9]
    base = [(a, b, c, round(1.0 - a - b - c, 4)) for a, b, c in pts]
    for t in (.5, .7, 1.0, 1.4, 2.0):
        for v in base:
            lams.append(tuple(t * x for x in v))
    extras = [(0, 0, 0, 0), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1),
              (1, 1, 0, 0), (.5, .5, 0, 0), (.5, .5, .5, .5), (1, .5, .25, .25)]
    lams += extras
    out = sorted({tuple(np.round(np.asarray(x, float), 4)) for x in lams})
    return np.array(out, float)


def random_lams(rng, n):
    a = rng.dirichlet(np.ones(4), size=n)
    t = np.exp(rng.uniform(np.log(0.4), np.log(2.2), size=n))
    return a * t[:, None]


def main():
    t0 = time.time()
    recs = load()
    rng = np.random.default_rng(SEED)
    fit = np.array([r['h'] == 0 for r in recs])
    test = ~fit
    print('lists', len(recs), 'fit', fit.sum(), 'test', test.sum(), 'seconds', round(time.time() - t0, 1))
    res = {}
    for mode in ('san', 'nnpop'):
        base = {r['qk']: (r['san'] if mode == 'san' else r['nn']) for r in recs}
        R = [dict(prep(r, base[r['qk']]), qk=r['qk'], h=r['h'], weak=r['weak'], mh=r['mh']) for r in recs]
        m0 = mrr_all(R, np.zeros(4))
        ceiling = []
        for rec in R:
            rr = 0.0
            tr = rec['tr0']
            if tr is None:
                ceiling.append(0.0); continue
            in_group = False
            for g in rec['gs']:
                if g['tpos'] is not None:
                    in_group = True
                    rr = 1.0 / (g['slots'][0] + 1)
            ceiling.append(rr if in_group else (1.0 / tr if tr <= 25 else 0.0))
        ceiling = np.array(ceiling)
        ship = mrr_all(R, SHIP_A)
        print(f'[{mode}] base MRR sum {m0.sum():.4f}  shipped4 {ship.sum():.4f}  ceiling {ceiling.sum():.4f} '
              f'(reach {ceiling.sum()-m0.sum():.4f})  truth r2-25 {int(sum(2 <= (r["tr0"] or 99) <= 25 for r in R))}')
        G = grid()
        M = np.vstack([mrr_all(R, lam) for lam in G])
        d = M - ship[None, :]
        fitd, testd = d[:, fit].sum(1), d[:, test].sum(1)
        i = int(np.argmax(fitd))
        j = int(np.argmax(testd))
        print(f'  grid {len(G)}  best-fit lam {np.round(G[i],3)} fit {fitd[i]:+.3f} test {testd[i]:+.3f}')
        print(f'  best-test lam {np.round(G[j],3)} fit {fitd[j]:+.3f} test {testd[j]:+.3f}')
        print(f'  shipped4 fit {0:.3f} test {0:.3f}; grid mean test {testd.mean():+.3f} p95 {np.quantile(testd,0.95):+.3f}')
        # procedure control: random lambda, fit-selected, >=200 draws
        proc = []
        for _ in range(200):
            rl = random_lams(rng, 200)
            RM = np.vstack([mrr_all(R, lam) for lam in rl]) - ship[None, :]
            k = int(np.argmax(RM[:, fit].sum(1)))
            proc.append((RM[k, fit].sum(), RM[k, test].sum()))
        proc = np.array(proc)
        print(f'  random-fit-selected test: mean {proc[:,1].mean():+.3f} p95 {np.quantile(proc[:,1],0.95):+.3f} '
              f'p_ge(lam*) {float((np.sum(proc[:,1] >= testd[i]-1e-12)+1)/(len(proc)+1)):.3f}  draws 200x200')
        # plain random lambda test distribution
        rl = random_lams(rng, DRAWS)
        RMt = np.vstack([mrr_all(R, lam) for lam in rl]) - ship[None, :]
        print(f'  random-lam test: mean {RMt[:, test].sum(1).mean():+.3f} p95 {np.quantile(RMt[:, test].sum(1),0.95):+.3f}')
        res[mode] = dict(base_mrr=float(m0.sum()), ship_mrr=float(ship.sum()), ceiling=float(ceiling.sum()),
                         best_fit=dict(lam=G[i].tolist(), fit=float(fitd[i]), test=float(testd[i])),
                         best_test=dict(lam=G[j].tolist(), fit=float(fitd[j]), test=float(testd[j])),
                         grid_n=len(G), grid_test_mean=float(testd.mean()), grid_test_p95=float(np.quantile(testd, 0.95)),
                         proc_mean=float(proc[:, 1].mean()), proc_p95=float(np.quantile(proc[:, 1], 0.95)),
                         proc_p=float((np.sum(proc[:, 1] >= testd[i] - 1e-12) + 1) / (len(proc) + 1)),
                         rand_mean=float(RMt[:, test].sum(1).mean()), rand_p95=float(np.quantile(RMt[:, test].sum(1), 0.95)))
        np.save(W / f't12w_{mode}_grid_mrr.npy', M)
        np.save(W / f't12w_{mode}_grid.npy', G)
        with open(W / f't12w_{mode}_lists.json', 'w') as fh:
            json.dump([dict(qk=rec['qk'], h=rec['h'], tr0=rec['tr0'],
                            groups=[[int(x) for x in g['slots']] for g in rec['gs']],
                            tpos=[g['tpos'] for g in rec['gs']]) for rec in R], fh)
        print('  seconds', round(time.time() - t0, 1))
    (W / 't12w_summary.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
