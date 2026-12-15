"""STRONGBASE: the same MSG-free bench, but the base order is the sanpier neural model + popularity prior
(the deployed pipeline's pre-fusion analogue) instead of popularity alone.

Base (deployed recipe, cell 0 CUSTOM = w_top 0.25 / w_mid 0.75, rank-1 taken from the 0.25-everywhere list V1):
    s_i = 1/(3 + rank_pop_i) + w_i / (3 + rank_nn_i)
with w_i = 0.25 for the V1 leader and 0.75 elsewhere; candidates are the 31 popularity-tier structures.

Arms (one change each, exactly the ones named in TASK_STRONGBASE):
    kz [0.5,0.5] | [0.5,0.85] | [0.5,1.0] | [0.65,0.5] | [0.65,0.65] | prior 1/(i+2) | top_n 40 (=31) | NLC | NLC+[0.5,0.85]

Writes analysis/deepseek/work/strongbase/arms.txt + arms.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
OUT = ROOT / 'analysis/deepseek/work/strongbase'
sys.path.insert(0, str(ROOT / 'analysis/deepseek'))
sys.path.insert(0, str(ROOT / 'ext' / 'ahmedberatozer__casmi26-glacier'))
import gl_fuse  # noqa: E402
from p514_bench2 import build  # noqa: E402

NBOOT = 10000
NLC_CELL = (ROOT / 'analysis/deepseek/nlc_patch_new.txt').read_text(encoding='utf-8')
NS: dict = {}
exec(compile(NLC_CELL[:NLC_CELL.index('def _nlc_apply')], 'nlc_cell', 'exec'), NS)
NS['NLC_RANK1'] = False
NS['NLC_W'] = 1.0


def z(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.zeros(len(v))
    mu, sd = v[ok].mean(), v[ok].std(ddof=1)
    return np.where(ok, (v - mu) / (sd + 1e-12), 0.0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mols = build(31)
    lam = {m['mid']: m for m in json.loads((ROOT / 'analysis/deepseek/work/lamleak/bench.json').read_text(encoding='utf-8'))}
    nn = json.loads((OUT / 'neural.json').read_text(encoding='utf-8'))
    nlc = json.loads((ROOT / 'analysis/deepseek/work/stack/nlc_scores.json').read_text(encoding='utf-8'))

    rows = []
    for m in mols:
        f = lam.get(m['mid'])
        if f is None or m['truth'] >= len(m['smis']):
            continue
        s = nn.get(m['mid']) or {}
        nsc = np.array([s.get(x, [np.nan] * 3)[2] for x in m['smis']], float)
        n = len(m['smis'])
        rp = np.arange(n)
        if np.isfinite(nsc).sum() >= 2:
            rn = np.argsort(np.argsort(-np.nan_to_num(nsc, nan=-1e9), kind='stable'), kind='stable')
        else:
            rn = rp.copy()
        v1 = 1.0 / (3 + rp) + 0.25 / (3 + rn)
        leader = int(np.argmax(v1))
        w = np.where(rp == leader, 0.25, 0.75)
        base = 1.0 / (3 + rp) + w / (3 + rn)
        order = list(np.lexsort((rp, -base)))              # stable: pop order breaks ties
        nlc_s = None
        if m['mid'] in nlc and nlc[m['mid']]['score'] is not None:
            nlc_s = dict(zip(f['smis'], nlc[m['mid']]['score']))
        rows.append(dict(mid=m['mid'], m=m, order=order, base=base, nsc=nsc, nlc=nlc_s,
                         nlc_strength=(nlc.get(m['mid']) or {}).get('strength', 0.0)))
    print(f'molecules with a strong base: {len(rows)}')

    POP = {'CLEAN': [r for r in rows if not lam[r['mid']]['truth_in_msg']],
           'NOT_TRAIN': [r for r in rows if not lam[r['mid']]['truth_in_msg_train']]}

    def mrr(rs, orders):
        out = np.zeros(len(rs))
        for k, (r, o) in enumerate(zip(rs, orders)):
            t = r['m']['truth']
            if t in o:
                out[k] = 1.0 / (o.index(t) + 1)
        return out

    def top1(rs, orders):
        return np.array([1.0 if o[0] == r['m']['truth'] else 0.0 for r, o in zip(rs, orders)])

    res = {}
    for pname, rs in POP.items():
        print('=' * 120)
        print(f'{pname}  n={len(rs)}  (rankable {sum(1 for r in rs if r["m"]["truth"] in r["order"])})')
        print('=' * 120)
        rng = np.random.default_rng(11)
        draws = rng.integers(0, len(rs), size=(NBOOT, len(rs)))

        def line(label, orders, ref):
            rr = mrr(rs, orders)
            d = rr[draws].mean(axis=1) - ref[draws].mean(axis=1)
            lo, hi = np.percentile(d, [2.5, 97.5])
            t1 = top1(rs, orders)
            print(f'  {label:34s} MRR {rr.mean():.4f}  d {rr.mean() - ref.mean():+.4f} [{lo:+.4f},{hi:+.4f}]'
                  f'  top1 {t1.mean():.4f} ({int(t1.sum())})')
            return rr, t1, (lo, hi)

        base_o = [r['order'] for r in rs]
        rr_b, _, _ = line('STRONG base (no fusion)', base_o, mrr(rs, [list(r['order']) for r in rs]))
        pop_o = [list(range(len(r['m']['smis']))) for r in rs]
        rr_pop = mrr(rs, pop_o)
        line('pop base (no fusion)', pop_o, rr_pop)
        kz_pop = []
        for r in rs:
            n = len(r['m']['smis'])
            kz_pop.append(gl_fuse.rerank_multi(r['m']['smis'], None, [1.0 / (i + 1) for i in range(n)], r['m']['fms'],
                                               [r['m']['sc']['metfrag'], r['m']['sc']['glacier']], [0.5, 0.5],
                                               top_n=n, min_covered=2))
        rr_kzp = mrr(rs, kz_pop)
        line('pop base + kz fusion (the old bench)', kz_pop, rr_pop)

        def fuse(r, lam_, beta=1.0, top_n=None):
            o0 = r['order']
            n = len(o0)
            smis = [r['m']['smis'][i] for i in o0]
            fms = [r['m']['fms'][i] for i in o0]
            b = [1.0 / (i + 1) ** beta for i in range(n)]
            o2 = gl_fuse.rerank_multi(smis, None, b, fms,
                                      [r['m']['sc']['metfrag'], r['m']['sc']['glacier']], list(lam_),
                                      top_n=top_n or n, min_covered=2)
            return [o0[i] for i in o2]

        def nlc_order(r, lam_=None, beta=1.0):
            o0 = r['order']
            smis = [r['m']['smis'][i] for i in o0]
            if r['nlc'] is None:
                return list(o0)
            sc = [r['nlc'].get(s, 0.0) for s in smis]
            M, _ = NS['nlc_rerank'](smis, sc, r['nlc_strength'], False)
            pos = {}
            for i, s in enumerate(smis):
                pos.setdefault(s, []).append(i)
            new = [pos[s].pop(0) for s in M]
            out = [o0[i] for i in new]
            if lam_ is not None:
                r2 = dict(r, order=out)
                return fuse(r2, lam_, beta=beta)
            return out

        def fuse_prior(r, k=2):
            o0 = r['order']
            n = len(o0)
            o2 = gl_fuse.rerank_multi([r['m']['smis'][i] for i in o0], None,
                                      [1.0 / (i + k) for i in range(n)],
                                      [r['m']['fms'][i] for i in o0],
                                      [r['m']['sc']['metfrag'], r['m']['sc']['glacier']], [0.5, 0.5],
                                      top_n=n, min_covered=2)
            return [o0[i] for i in o2]

        kz = [fuse(r, (0.5, 0.5)) for r in rs]
        rr_kz, t1_kz, _ = line('  kz [0.5,0.5]', kz, rr_b)
        arms = {
            '[0.5,0.85]': [fuse(r, (0.5, 0.85)) for r in rs],
            '[0.5,1.0]': [fuse(r, (0.5, 1.0)) for r in rs],
            '[0.65,0.5]': [fuse(r, (0.65, 0.5)) for r in rs],
            '[0.65,0.65]': [fuse(r, (0.65, 0.65)) for r in rs],
            'prior 1/(i+2)': [fuse_prior(r) for r in rs],
            'top_n 40 (=31 here)': [fuse(r, (0.5, 0.5), top_n=31) for r in rs],
            'NLC': [nlc_order(r) for r in rs],
            'NLC + [0.5,0.85]': [nlc_order(r, (0.5, 0.85)) for r in rs],
        }
        for label, orders in arms.items():
            rr, t1, ci = line(label, orders, rr_b)
            res[f'{pname}|{label}'] = dict(mrr=float(rr.mean()), dmrr_vs_base=float(rr.mean() - rr_b.mean()),
                                           dmrr_vs_kz=float(rr.mean() - rr_kz.mean()),
                                           ci_vs_base=[float(x) for x in ci], top1=float(t1.mean()),
                                           top1_n=int(t1.sum()))
        res[f'{pname}|base'] = dict(mrr=float(rr_b.mean()), top1=float(top1(rs, base_o).mean()))
        res[f'{pname}|kz'] = dict(mrr=float(rr_kz.mean()), top1=float(t1_kz.mean()), top1_n=int(t1_kz.sum()))
        res[f'{pname}|pop_kz'] = dict(mrr=float(rr_kzp.mean()))

    (OUT / 'arms.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
    print('\nwrote', OUT / 'arms.json')


if __name__ == '__main__':
    main()
