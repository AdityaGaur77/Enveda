"""Strong-base bench: the base order is the deployed pipeline's pre-fusion consensus (popularity + sanpier neural),
then the fusion arms are re-measured on top of it.

Base (CUSTOM/V2 consensus arithmetic used by the 0.480-family pipeline):
    v1     = 1/(3+rank_pop) + 0.25/(3+rank_neural)          -> its leader is the 'leader'
    base   = 1/(3+rank_pop) + w_i/(3+rank_neural),  w_i = 0.25 for the leader, else 0.75
Candidates: work/isobench build at 31 (all same-formula tier candidates); arm 'top_n 40' fuses the whole 31.

Arms (one change off kz-on-this-base):
    kz [0.5,0.5] | [0.5,0.85] | [0.5,1.0] | [0.65,0.5] | [0.65,0.65] | prior 1/(i+2) |
    NLC W=1.0 | NLC -> [0.5,0.85] | top_n = all 31 (the board's top40 arm)
References: pop order, strong base (no fusion), and kz on the pop order (the old bench).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
D = ROOT / 'analysis/deepseek/work'
sys.path.insert(0, str(ROOT / 'ext' / 'ahmedberatozer__casmi26-glacier'))
sys.path.insert(0, str(ROOT / 'analysis/deepseek'))
import gl_fuse  # noqa: E402
from p514_bench2 import build  # noqa: E402

NBOOT = 10000
K_RRF = 3.0
W_TOP, W_MID = 0.25, 0.75


def load_neural():
    return json.loads((D / 'strongbase/neural.json').read_text(encoding='utf-8'))


def base_order(m, nn_map):
    n = len(m['smis'])
    pop = np.array([np.nan if m['sc']['pop'].get(s) is None else m['sc']['pop'][s] for s in m['smis']], float)
    neu = np.array([np.nan if nn_map.get(s) is None else nn_map[s][2] for s in m['smis']], float)
    rp = np.where(np.isfinite(pop), np.argsort(np.argsort(-np.nan_to_num(pop, nan=-1e9), kind='stable')) + 1.0,
                  float(n))
    rn = np.where(np.isfinite(neu), np.argsort(np.argsort(-np.nan_to_num(neu, nan=-1e9), kind='stable')) + 1.0,
                  float(n))
    v1 = 1.0 / (K_RRF + rp) + W_TOP / (K_RRF + rn)
    leader = int(np.argmax(v1))
    sc = 1.0 / (K_RRF + rp) + (W_TOP if i == leader else W_MID) / (K_RRF + rn) for i in range(n)
    sc = np.array(list(sc), float)
    sc[~np.isfinite(pop) & ~np.isfinite(neu)] = -1e9
    return list(np.argsort(-sc, kind='stable'))


def fuse(m, order, lam, koff=0, top_n=25, beta=1.0):
    smis = [m['smis'][i] for i in order]
    fms = [m['fms'][i] for i in order]
    b = [1.0 / (koff + i + 1) ** beta for i in range(len(order))]
    o = gl_fuse.rerank_multi(smis, None, b, fms, [m['sc']['metfrag'], m['sc']['glacier']], list(lam),
                             top_n=top_n, min_covered=2)
    return [order[i] for i in o]


def main():
    mols = build(31)
    lam = json.loads((D / 'lamleak/bench.json').read_text(encoding='utf-8'))
    flags = {m['mid']: (not m['truth_in_msg'], not m['truth_in_msg_train']) for m in lam}
    nlc = json.loads((D / 'stack/nlc_scores.json').read_text(encoding='utf-8'))
    nn = load_neural()
    cell = (ROOT / 'analysis/deepseek/nlc_patch_new.txt').read_text(encoding='utf-8')
    NS = {}
    exec(compile(cell[:cell.index('def _nlc_apply')], 'nlc_cell', 'exec'), NS)
    NS['NLC_RANK1'] = False

    nlc_map = {}
    for m in lam:
        rec = nlc.get(m['mid'])
        if rec and rec.get('score') is not None:
            nlc_map[m['mid']] = (dict(zip(m['smis'], rec['score'])), rec.get('strength', 0.0))

    keep = []
    for m in mols:
        if m['mid'] not in flags:
            continue
        m['clean'], m['not_train'] = flags[m['mid']]
        keep.append(m)
    mols = keep
    nn_cov = sum(1 for m in mols if any(nn.get(m['mid'], {}).get(s) is not None for s in m['smis']))
    print(f'bench molecules {len(mols)} (clean {sum(m["clean"] for m in mols)}, '
          f'not_train {sum(m["not_train"] for m in mols)})  cands med '
          f'{int(np.median([len(m["smis"]) for m in mols]))}  neural-covered {nn_cov}  NLC-scored {len(nlc_map)}')

    res_all = {}
    for pname, rows in (('CLEAN', [m for m in mols if m['clean']]),
                        ('NOT_TRAIN', [m for m in mols if m['not_train']])):
        print('=' * 122)
        print(f'{pname}  n={len(rows)}')
        print('=' * 122)
        pop_orders = [list(np.argsort(-np.array([np.nan if m['sc']['pop'].get(s) is None else m['sc']['pop'][s]
                                                 for s in m['smis']], float), kind='stable')) for m in rows]
        nn_only = [list(np.argsort(-np.array([-1e9 if nn.get(m['mid'], {}).get(s) is None else
                                              nn[m['mid']][s][2] for s in m['smis']], float), kind='stable'))
                   for m in rows]
        base = [base_order(m, nn.get(m['mid'], {})) for m in rows]

        def mrr(orders):
            out = np.zeros(len(rows))
            for k, (m, o) in enumerate(zip(rows, orders)):
                t = m['truth']
                if t in o:
                    out[k] = 1.0 / (o.index(t) + 1)
            return out

        def top1(orders):
            return np.array([1.0 if o[0] == m['truth'] else 0.0 for m, o in zip(rows, orders)])

        def report(label, orders):
            r = mrr(orders)
            print(f'  base[{label:16s}] MRR {r.mean():.4f}  top1 {top1(orders).mean():.4f} '
                  f'({int(top1(orders).sum())})')
            return r

        report('pop order', pop_orders)
        report('neural only', nn_only)
        base_r = report('strong base', base)
        old_kz = [fuse(m, o, (0.5, 0.5), top_n=len(o)) for m, o in zip(rows, pop_orders)]
        old_r = report('pop + kz fusion', old_kz)
        print(f'  fusion on the pop order is worth {old_r.mean()-base_r.mean():+.4f} MRR here; '
              f'top1 {top1(old_kz).mean()-top1(base).mean():+.4f}')

        kz = [fuse(m, o, (0.5, 0.5)) for m, o in zip(rows, base)]
        rr_kz = mrr(kz)
        rng = np.random.default_rng(11)
        draws = rng.integers(0, len(rows), size=(NBOOT, len(rows)))
        bd = rr_kz[draws].mean(axis=1)
        res = dict(base=float(base_r.mean()), base_top1=float(top1(base).mean()),
                   pop=float(report.__self__ if False else 0.0))

        def arm(label, orders):
            rr = mrr(orders)
            d = rr[draws].mean(axis=1) - bd
            lo, hi = np.percentile(d, [2.5, 97.5])
            fix = sum(1 for m, o, k in zip(rows, orders, kz) if o[0] == m['truth'] and not (k[0] == m['truth']))
            brk = sum(1 for m, o, k in zip(rows, orders, kz) if not (o[0] == m['truth']) and k[0] == m['truth'])
            print(f'  {label:24s} MRR {rr.mean():.4f}  dMRR {rr.mean()-rr_kz.mean():+.4f} '
                  f'[{lo:+.4f},{hi:+.4f}]  top1 {top1(orders).mean():.4f}  +{fix}/-{brk}  '
                  f'(vs base {rr.mean()-base_r.mean():+.4f})')
            return dict(mrr=float(rr.mean()), dmrr=float(rr.mean() - rr_kz.mean()), ci=[float(lo), float(hi)],
                        top1=float(top1(orders).mean()), fixed=int(fix), broken=int(brk),
                        vs_base=float(rr.mean() - base_r.mean()))

        print(f'  {"kz on strong base":24s} MRR {rr_kz.mean():.4f}  '
              f'top1 {top1(kz).mean():.4f}  (fusion worth {rr_kz.mean()-base_r.mean():+.4f} over the base)')
        res['kz'] = dict(mrr=float(rr_kz.mean()), top1=float(top1(kz).mean()),
                         vs_base=float(rr_kz.mean() - base_r.mean()))
        res['gl085'] = arm('[0.5,0.85]', [fuse(m, o, (0.5, 0.85)) for m, o in zip(rows, base)])
        res['gl100'] = arm('[0.5,1.0]', [fuse(m, o, (0.5, 1.0)) for m, o in zip(rows, base)])
        res['ice065'] = arm('[0.65,0.5]', [fuse(m, o, (0.65, 0.5)) for m, o in zip(rows, base)])
        res['p6565'] = arm('[0.65,0.65]', [fuse(m, o, (0.65, 0.65)) for m, o in zip(rows, base)])
        res['iplus2'] = arm('prior 1/(i+2)', [fuse(m, o, (0.5, 0.5), koff=1) for m, o in zip(rows, base)])
        res['top_all'] = arm(f'top_n=all({int(np.median([len(m["smis"]) for m in rows]))})',
                             [fuse(m, o, (0.5, 0.5), top_n=len(o)) for m, o in zip(rows, base)])

        def with_nlc(m, o):
            rec = nlc_map.get(m['mid'])
            if not rec:
                return list(o)
            sc, strength = rec
            smis = [m['smis'][i] for i in o]
            v = np.array([0.0 if sc.get(s) is None else float(sc[s]) for s in smis])
            NS['NLC_W'] = 1.0
            M, _ = NS['nlc_rerank'](smis, v, strength, False)
            pos = {}
            for i, s in enumerate(smis):
                pos.setdefault(s, []).append(i)
            return [o[i] for s in M for i in [pos[s].pop(0)]]

        res['nlc'] = arm('NLC W=1.0', [fuse(m, with_nlc(m, o), (0.5, 0.5)) for m, o in zip(rows, base)])
        res['nlc_gl085'] = arm('NLC -> [0.5,0.85]',
                               [fuse(m, with_nlc(m, o), (0.5, 0.85)) for m, o in zip(rows, base)])
        res_all[pname] = res

    (D / 'strongbase/arms.json').write_text(json.dumps(res_all, indent=1), encoding='utf-8')
    print('\nwrote', D / 'strongbase/arms.json')


if __name__ == '__main__':
    main()
