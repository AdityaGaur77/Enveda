"""STACK: NLC x lambdas x order, on the MSG-free bench (lam_leak.md populations).

Arms, for lambda pairs [0.5,0.5] (kz), [0.5,0.85], [0.5,1.0], [0.5,1.25]:
  fusion only                - gl_fuse.rerank_multi on the popularity order (the kz arithmetic)
  NLC -> fusion              - NLC re-sorts ranks 2-25 of the popularity order, then the fusion runs on that order
                               (the Family-B deployed order: nlc.md patch sits before the fusion cell)
  fusion -> NLC              - fusion first, then NLC re-sorts ranks 2-25 of the fused list (NLC last)
  NLC alone                  - reference only

Baseline for every delta: kz [0.5, 0.5] with no NLC. Also reported: each stack vs fusion-alone at the same
lambdas, which isolates what NLC adds on top of the lambda change.

Populations: CLEAN = truth InChIKey-14 absent from MassSpecGym any fold (n=394);
             NOT_TRAIN = truth absent from the MassSpecGym train fold (n=541).

Writes analysis/deepseek/work/stack/arms.json and prints everything.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
OUT = ROOT / 'analysis/deepseek/work/stack'
sys.path.insert(0, str(ROOT / 'ext' / 'ahmedberatozer__casmi26-glacier'))
import gl_fuse  # noqa: E402

CELL = (ROOT / 'analysis/deepseek/nlc_patch_new.txt').read_text(encoding='utf-8')
NS: dict = {}
exec(compile(CELL[:CELL.index('def _nlc_apply')], 'nlc_cell', 'exec'), NS)
NS['NLC_RANK1'] = False
NS['NLC_W'] = 1.0

LAMS = [('kz', (0.5, 0.5)), ('gl085', (0.5, 0.85)), ('gl100', (0.5, 1.0)), ('gl125', (0.5, 1.25))]
NBOOT = 10000


def fuse_on(m, order, lam):
    n = len(order)
    smis2 = [m['smis'][i] for i in order]
    fms2 = [m['fms'][i] for i in order]
    b = [1.0 / (i + 1) for i in range(n)]
    cols = [m['sc']['metfrag'], m['sc']['glacier']]
    o2 = gl_fuse.rerank_multi(smis2, None, b, fms2, cols, list(lam), top_n=n, min_covered=2)
    return [order[i] for i in o2]


def nlc_on(m, order, rec):
    """NLC re-sort of ranks 2-25 applied to the given order (list of indices into m['smis'])."""
    if rec['score'] is None:
        return list(order), False
    L = [m['smis'][i] for i in order]
    sc = np.asarray([rec['score'][i] for i in order], dtype=float)
    M, _ = NS['nlc_rerank'](L, sc, rec['strength'], False)
    pos = {}
    for i, s in enumerate(L):
        pos.setdefault(s, []).append(i)
    new = []
    for s in M:
        new.append(pos[s].pop(0))
    return [order[i] for i in new], new != list(range(len(new)))


def mrr_rank1(mols, orders):
    tot = n1 = 0.0
    for m, o in zip(mols, orders):
        t = m['truth']
        if t < len(o):
            tot += 1.0 / (o.index(t) + 1)
        n1 += int(o[0] == t)
    return tot / len(mols), int(n1)


def rrs(mols, orders):
    out = np.zeros(len(mols))
    for k, (m, o) in enumerate(zip(mols, orders)):
        t = m['truth']
        if t < len(o):
            out[k] = 1.0 / (o.index(t) + 1)
    return out


def main():
    mols = json.loads((ROOT / 'analysis/deepseek/work/lamleak/bench.json').read_text(encoding='utf-8'))
    scores = json.loads((OUT / 'nlc_scores.json').read_text(encoding='utf-8'))
    for m in mols:
        m['nlc'] = scores.get(m['mid'], dict(score=None, strength=0.0, fired_pop=False))

    POP = {
        'CLEAN (n=394)': [m for m in mols if not m['truth_in_msg']],
        'NOT_TRAIN (n=541)': [m for m in mols if not m['truth_in_msg_train']],
    }

    rng = np.random.default_rng(20261201)
    result = {}
    for pname, rows in POP.items():
        print('=' * 128)
        print(pname)
        print('=' * 128)

        pop_orders = [list(range(len(m['smis']))) for m in rows]
        kz_orders = [fuse_on(m, list(range(len(m['smis']))), (0.5, 0.5)) for m in rows]
        nlc_alone = [nlc_on(m, list(range(len(m['smis']))), m['nlc'])[0] for m in rows]
        nlc_fired_pop = sum(int(nlc_on(m, list(range(len(m['smis']))), m['nlc'])[1]) for m in rows)

        kz_mrr, kz_n1 = mrr_rank1(rows, kz_orders)
        rr_kz = rrs(rows, kz_orders)
        idx = np.arange(len(rows))
        draws = rng.integers(0, len(rows), size=(NBOOT, len(rows)))

        arms = {}

        def record(name, orders, fused_only_orders=None):
            mrr, n1 = mrr_rank1(rows, orders)
            rr = rrs(rows, orders)
            d = rr[draws].mean(axis=1) - rr_kz[draws].mean(axis=1)
            lo, hi = np.percentile(d, [2.5, 97.5])
            fixed = sum(1 for m, o, k in zip(rows, orders, kz_orders) if o[0] == m['truth'] and m['truth'] < len(o)
                        and not (k[0] == m['truth']))
            broken = sum(1 for m, o, k in zip(rows, orders, kz_orders) if not (o[0] == m['truth']) and m['truth'] < len(o)
                         and k[0] == m['truth'])
            rec = dict(mrr=mrr, rank1=n1, dmrr=mrr - kz_mrr, ci=[float(lo), float(hi)],
                       p_le0=float((d <= 0).mean()), fixed=fixed, broken=broken)
            if fused_only_orders is not None:
                fo = fused_only_orders
                f_mrr, f_n1 = mrr_rank1(rows, fo)
                rr_f = rrs(rows, fo)
                df = rr[draws].mean(axis=1) - rr_f[draws].mean(axis=1)
                rec['dmrr_vs_fused'] = mrr - f_mrr
                rec['ci_vs_fused'] = [float(x) for x in np.percentile(df, [2.5, 97.5])]
                rec['fixed_vs_fused'] = sum(1 for m, o, f in zip(rows, orders, fo)
                                            if o[0] == m['truth'] and not (f[0] == m['truth']))
                rec['broken_vs_fused'] = sum(1 for m, o, f in zip(rows, orders, fo)
                                             if not (o[0] == m['truth']) and f[0] == m['truth'])
            arms[name] = rec
            return rec

        print(f'  NLC fired on {nlc_fired_pop}/{len(rows)} molecules (popularity order)')
        record('pop base (no fusion, no NLC)', pop_orders)
        record('kz [0.5, 0.5] (no NLC)', kz_orders)
        record('NLC alone (W=1.0)', nlc_alone)

        fired_after = {}
        for tag, lam in LAMS:
            fused = [fuse_on(m, list(range(len(m['smis']))), lam) for m in rows]
            nb = [nlc_on(m, list(range(len(m['smis']))), m['nlc'])[0] for m in rows]
            before = [fuse_on(m, o, lam) for m, o in zip(rows, nb)]
            after, fa = [], 0
            for m, o in zip(rows, fused):
                o2, ch = nlc_on(m, o, m['nlc'])
                after.append(o2)
                fa += int(ch)
            fired_after[tag] = fa
            name_f = f'fusion [{lam[0]}, {lam[1]}] alone'
            record(name_f, fused)
            record(f'NLC -> fusion [{lam[0]}, {lam[1]}]', before, fused_only_orders=fused)
            record(f'fusion [{lam[0]}, {lam[1]}] -> NLC', after, fused_only_orders=fused)

        print(f'\n  {"arm":40s} {"MRR":>7s} {"dMRR":>8s} {"95% CI":>20s} {"r1":>4s} '
              f'{"+fix":>5s} {"-brk":>5s}  {"vs fusion-alone":>28s}')
        for name, r in arms.items():
            ci = f'[{r["ci"][0]:+.4f},{r["ci"][1]:+.4f}]'
            extra = ''
            if 'dmrr_vs_fused' in r:
                extra = (f'{r["dmrr_vs_fused"]:+.4f} [{r["ci_vs_fused"][0]:+.4f},'
                         f'{r["ci_vs_fused"][1]:+.4f}] +{r["fixed_vs_fused"]}/-{r["broken_vs_fused"]}')
            print(f'  {name:40s} {r["mrr"]:7.4f} {r["dmrr"]:+8.4f} {ci:>20s} {r["rank1"]:4d} '
                  f'{r["fixed"]:5d} {r["broken"]:5d}  {extra:>28s}')
        print(f'\n  NLC fires inside the stack (fused order): {fired_after}')

        # the order contrast, on identical molecules
        print('\n  ORDER CONTRAST (before minus after), paired:')
        for tag, lam in LAMS:
            b = [fuse_on(m, o, lam) for m, o in zip(rows, [nlc_on(m, list(range(len(m['smis']))), m['nlc'])[0] for m in rows])]
            a = [nlc_on(m, fuse_on(m, list(range(len(m['smis']))), lam), m['nlc'])[0] for m in rows]
            rb, ra = rrs(rows, b), rrs(rows, a)
            d = rb[draws].mean(axis=1) - ra[draws].mean(axis=1)
            lo, hi = np.percentile(d, [2.5, 97.5])
            # per-molecule wins
            up = sum(1 for x, y in zip(rb, ra) if x > y + 1e-12)
            dn = sum(1 for x, y in zip(rb, ra) if x < y - 1e-12)
            print(f'    [{lam[0]}, {lam[1]}]: before {rb.mean():.4f}  after {ra.mean():.4f}  '
                  f'diff {rb.mean()-ra.mean():+.4f} [{lo:+.4f},{hi:+.4f}]  better {up} / worse {dn}')

        result[pname] = dict(arms=arms, nlc_fired_pop=nlc_fired_pop, nlc_fired_after=fired_after)

    (OUT / 'arms.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
    print('\nwrote', OUT / 'arms.json')


if __name__ == '__main__':
    main()
