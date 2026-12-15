"""STRONGBASE — the MSG-free isomer bench with a STRONG base order.

Why: work/lamleak/bench.json orders its 25 candidates by the popularity prior (kz MRR 0.4292 clean), while the
real pipeline's own list puts the truth at rank 1 in 54 % of molecules (budget.md SIM: 377/694) and the hidden
board probe says 44 %. A bench that starts at 0.29 top-1 over-rewards reordering.

Base (the deployed pre-fusion consensus, cell 0 CUSTOM = w_top 0.25 / w_mid 0.75, RRF_OFFSET 3):
    v1     = 1/(3+rank_pop) + 0.25/(3+rank_nn)
    base   = 1/(3+rank_pop) + w_i/(3+rank_nn),  w_i = 0.25 for the v1 leader, else 0.75
rank_nn comes from the sanpier spectrum-candidate model (best_validation_model.pt, same math as the p464 NEURAL
cell: cos/T + 2*fp, mean over spectra), scored over the whole isobench candidate list.

Populations: CLEAN (truth nowhere in MassSpecGym) and NOT_TRAIN (truth not in the MSG train fold -- also unseen by
the neural model, which was fitted on that fold). Rivals are popular MSG structures, so rival scores are if anything
inflated, which weakens the base: conservative.

Arms are one change each off kz-on-this-base, exactly the list in TASK_STRONGBASE. Two list lengths are run:
AS-DEPLOYED (25 = the submission length, the same candidate set as the old bench) and WIDE (31, so the reach arm
has somewhere to reach).

python analysis/deepseek/sb_arms2.py  -> work/strongbase/arms.txt + arms.json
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
K_RRF = 3.0
W_TOP, W_MID = 0.25, 0.75


def zs(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.zeros(len(v))
    mu, sd = v[ok].mean(), v[ok].std(ddof=1)
    return np.where(ok, (v - mu) / (sd + 1e-12), 0.0)


def make(nn, flags, nlc, nlc_cell, topn):
    mols = []
    cell = (ROOT / 'analysis/deepseek/nlc_patch_new.txt').read_text(encoding='utf-8')
    NS = {}
    exec(compile(cell[:cell.index('def _nlc_apply')], 'nlc_cell', 'exec'), NS)
    NS['NLC_RANK1'] = False
    for m in build(topn):
        if m['mid'] not in flags:
            continue
        clean, not_train = flags[m['mid']]
        s = nn.get(m['mid'], {})
        nsc = np.array([np.nan if s.get(x) is None else float(s[x][2]) for x in m['smis']], float)
        n = len(m['smis'])
        nn_rank = np.argsort(np.argsort(-np.nan_to_num(nsc, nan=-1e9), kind='stable'), kind='stable') + 1.0
        pop_rank = np.arange(1, n + 1, dtype=float)          # build() is pop-descending, stable
        v1 = 1.0 / (K_RRF + pop_rank) + W_TOP / (K_RRF + nn_rank)
        leader = int(np.argmax(v1))
        w = np.where(np.arange(n) == leader, W_TOP, W_MID)
        base = 1.0 / (K_RRF + pop_rank) + w / (K_RRF + nn_rank)
        order = list(np.lexsort((np.arange(n), -base)))
        rec = nlc.get(m['mid'])
        nlc_map = dict(zip(m['smis'], rec['score'])) if rec and rec.get('score') else None
        mols.append(dict(mid=m['mid'], smis=m['smis'], fms=m['fms'], truth=m['truth'],
                         ice=m['sc']['metfrag'], gl=m['sc']['glacier'], pop=m['sc']['pop'],
                         nsc=nsc, order=order, nlc=nlc_map,
                         nlc_strength=(rec or {}).get('strength', 0.0), ns=NS,
                         clean=clean, not_train=not_train))
    return mols


def fuse(m, order, lam, koff=0, top_n=25):
    smis = [m['smis'][i] for i in order]
    fms = [m['fms'][i] for i in order]
    n = len(order)
    b = [1.0 / (koff + i + 1) for i in range(n)]
    o = gl_fuse.rerank_multi(smis, None, b, fms, [m['ice'], m['gl']], list(lam),
                             top_n=min(top_n, n), min_covered=2)
    return [order[i] for i in o]


def with_nlc(m, order, w):
    """NLC reorder with the cell's own math: key = -log(i+1) + w*score_i, position 0 pinned."""
    if m['nlc'] is None:
        return list(order)
    smis = [m['smis'][i] for i in order]
    sc = np.array([0.0 if m['nlc'].get(s) is None else float(m['nlc'][s]) for s in smis])
    ns = m['ns']
    ns['NLC_W'] = float(w)
    new, _ = ns['nlc_rerank'](smis, list(sc), m['nlc_strength'], False)
    pos = {}
    for i, s in enumerate(smis):
        pos.setdefault(s, []).append(i)
    return [order[i] for s in new for i in [pos[s].pop(0)]]


def rr(mols, orders):
    out = np.zeros(len(mols))
    for k, (m, o) in enumerate(zip(mols, orders)):
        t = m['truth']
        if t in o and o.index(t) < 25:
            out[k] = 1.0 / (o.index(t) + 1)
    return out


def top1(mols, orders):
    return np.array([1.0 if o[0] == m['truth'] else 0.0 for m, o in zip(mols, orders)])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lam = json.loads((ROOT / 'analysis/deepseek/work/lamleak/bench.json').read_text(encoding='utf-8'))
    flags = {m['mid']: (not m['truth_in_msg'], not m['truth_in_msg_train']) for m in lam}
    nn = json.loads((OUT / 'neural.json').read_text(encoding='utf-8'))
    nlc = json.loads((ROOT / 'analysis/deepseek/work/stack/nlc_scores.json').read_text(encoding='utf-8'))

    log = []

    def P(s=''):
        print(s)
        log.append(s)

    for topn in (25, 31):
        mols = make(nn, flags, nlc, None, topn)
        cov = float(np.mean([np.isfinite(m['nsc']).sum() / len(m['smis']) for m in mols]))
        P('#' * 122)
        P(f'# LIST LENGTH {topn}  ({"as deployed" if topn == 25 else "wide, so the reach arm has room"})')
        P(f'# molecules {len(mols)}   mean neural coverage of candidates {cov:.3f}   '
          f'median list {int(np.median([len(m["smis"]) for m in mols]))}')
        P('#' * 122)
        for pname, rows in (('CLEAN', [m for m in mols if m['clean']]),
                            ('NOT_TRAIN', [m for m in mols if m['not_train']])):
            P('')
            P(f'=== {pname}  n={len(rows)} ===')
            pop_o = [list(range(len(m['smis']))) for m in rows]
            base_o = [m['order'] for m in rows]
            nn_o = [list(np.argsort(-np.nan_to_num(m['nsc'], nan=-1e9), kind='stable')) for m in rows]

            def show(label, orders, ref=None):
                r = rr(rows, orders)
                t = top1(rows, orders)
                s = (f'  {label:28s} MRR {r.mean():.4f}  top1 {t.mean():.4f} ({int(t.sum())})')
                if ref is not None:
                    s += f'   vs {ref} {r.mean() - ref[0].mean():+.4f}'
                P(s)
                return r

            show('pop order (old bench base)', pop_o)
            r_nn = show('neural only', nn_o)
            r_pop = rr(rows, pop_o)
            r_base = show('STRONG base (pop+neural)', base_o)
            old_kz = [fuse(m, o, (0.5, 0.5)) for m, o in zip(rows, pop_o)]
            r_oldkz = show('pop + kz fusion (old bench)', old_kz)
            P(f'  => the base itself is {r_base.mean() - r_pop.mean():+.4f} over the old bench base; '
              f'fusion on the OLD base was {r_oldkz.mean() - r_pop.mean():+.4f}')

            kz = [fuse(m, o, (0.5, 0.5)) for m, o in zip(rows, base_o)]
            r_kz = rr(rows, kz)
            t_kz = top1(rows, kz)
            P(f'  {"kz [0.5,0.5] on strong base":28s} MRR {r_kz.mean():.4f}  top1 {t_kz.mean():.4f} ({int(t_kz.sum())})'
              f'   fusion worth {r_kz.mean() - r_base.mean():+.4f} over the base')
            rng = np.random.default_rng(11)
            draws = rng.integers(0, len(rows), size=(NBOOT, len(rows)))
            bd = r_kz[draws].mean(axis=1)
            base_d = r_base[draws].mean(axis=1)
            res = {}

            def arm(label, orders):
                r = rr(rows, orders)
                d = r[draws].mean(axis=1) - bd
                lo, hi = np.percentile(d, [2.5, 97.5])
                fix = sum(1 for m, o, k in zip(rows, orders, kz) if o[0] == m['truth'] and k[0] != m['truth'])
                brk = sum(1 for m, o, k in zip(rows, orders, kz) if o[0] != m['truth'] and k[0] == m['truth'])
                t = top1(rows, orders)
                db = r[draws].mean(axis=1) - base_d
                blo, bhi = np.percentile(db, [2.5, 97.5])
                P(f'  {label:28s} MRR {r.mean():.4f}  d {r.mean() - r_kz.mean():+.4f} [{lo:+.4f},{hi:+.4f}]'
                  f'  top1 {t.mean():.4f}  +{fix}/-{brk}  | vs base {r.mean() - r_base.mean():+.4f}'
                  f' [{blo:+.4f},{bhi:+.4f}]')
                res[label] = dict(mrr=float(r.mean()), dmrr=float(r.mean() - r_kz.mean()),
                                  ci=[float(lo), float(hi)], top1=float(t.mean()), fixed=int(fix),
                                  broken=int(brk), dbase=float(r.mean() - r_base.mean()),
                                  ci_base=[float(blo), float(bhi)])
                return res[label]

            P('  -- queued / candidate arms, one change each vs kz-on-strong-base --')
            arm('[0.5,0.85]', [fuse(m, o, (0.5, 0.85)) for m, o in zip(rows, base_o)])
            arm('[0.5,1.0]', [fuse(m, o, (0.5, 1.0)) for m, o in zip(rows, base_o)])
            arm('[0.65,0.5]', [fuse(m, o, (0.65, 0.5)) for m, o in zip(rows, base_o)])
            arm('[0.65,0.65]', [fuse(m, o, (0.65, 0.65)) for m, o in zip(rows, base_o)])
            arm('prior 1/(i+2)', [fuse(m, o, (0.5, 0.5), koff=1) for m, o in zip(rows, base_o)])
            if topn > 25:
                arm(f'top_n {len(rows[0]["smis"])} (reach)', [fuse(m, o, (0.5, 0.5), top_n=len(o))
                                                              for m, o in zip(rows, base_o)])
            else:
                P(f'  {"top_n 40 (reach)":28s} n/a at this list length (25 = the whole list)')
            nlc_n = sum(1 for m in rows if m['nlc'] is not None)
            if nlc_n >= len(rows) // 2:
                arm('NLC W=1.0', [fuse(m, with_nlc(m, o, 1.0), (0.5, 0.5)) for m, o in zip(rows, base_o)])
                arm('NLC W=1.0 -> [0.5,0.85]', [fuse(m, with_nlc(m, o, 1.0), (0.5, 0.85))
                                                for m, o in zip(rows, base_o)])
            else:
                P(f'  {"NLC W=1.0":28s} n/a: cached NLC scores exist for {nlc_n}/{len(rows)} of this population')
            res['__kz__'] = dict(mrr=float(r_kz.mean()), top1=float(t_kz.mean()))
            res['__base__'] = dict(mrr=float(r_base.mean()), top1=float(top1(rows, base_o).mean()))
            res['__pop__'] = dict(mrr=float(r_pop.mean()), top1=float(top1(rows, pop_o).mean()))
            res['__oldkz__'] = dict(mrr=float(r_oldkz.mean()), top1=float(top1(rows, old_kz).mean()))
            json.dump(res, open(OUT / f'arms_{topn}_{pname}.json', 'w'), indent=1)
        P('')
    (OUT / 'arms.txt').write_text('\n'.join(log) + '\n', encoding='utf-8')
    print('\nwrote', OUT / 'arms.txt')


if __name__ == '__main__':
    main()
