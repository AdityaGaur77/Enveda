"""R14_PLANT gate: fire anatomy + pricing + controls under the NP-knowledge-table classification.

Everything here mirrors what the shipped cell will do:
  plant        = ik14 whose `kingdoms` string contains Archaeplastida (plus genus-table plants if present)
  nonplant_only= ik14 with a non-null kingdom string, no Archaeplastida, and >=1 of Fungi/Metazoa/Bacteria
Reads only analysis/deepseek/ files; writes work/r14p_gate.json.
"""
import os, json, hashlib, pickle
import numpy as np
import pandas as pd

W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
D = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\p524_kaggle_out\natural_product_knowledge_table'
PANEL = r'C:\Users\adity\Downloads\Enveda\ext\dmitriigluzdov__casmi26-natural-product-panel-benchmark'


# ---------------------------------------------------------------- sets (what the cell builds)
def build_sets(npd, genus=None):
    k = npd['kingdoms'].fillna('').astype(str)
    has = k.str.len() > 0
    plant = set(npd.loc[has & k.str.contains('Archaeplastida', case=False), 'scorer_key'])
    nonplant = set(npd.loc[has & ~k.str.contains('Archaeplastida', case=False)
                         & k.str.contains('Fungi|Metazoa|Bacteria', case=False), 'scorer_key'])
    n_plant_from_genus = 0
    if genus is not None:
        gp = set(genus.loc[genus['kingdom'] == 'Archaeplastida', 'ik14'].dropna())
        n_plant_from_genus = len(gp - plant)
        plant |= gp
        gn = set(genus.loc[genus['kingdom'].isin(['Fungi', 'Metazoa', 'Bacteria']), 'ik14'].dropna())
        nonplant |= (gn - plant)
    # never both
    nonplant -= plant
    return plant, nonplant, dict(plant=len(plant), nonplant=len(nonplant),
                                 plant_added_by_genus=n_plant_from_genus)


# ---------------------------------------------------------------- benches
def bf(csv):
    d = pd.read_csv(os.path.join(W, csv))
    return {r.qk: (r.truth if isinstance(r.truth, str) else None) for r in d.itertuples()}


def lists_v69():
    c = pd.read_parquet(os.path.join(W, 'web1208_v69_cands.parquet'))
    out = {}
    for q, g in c.groupby('qk'):
        out[q] = g.sort_values('final_rank').skey.tolist()
    return out


def lists_pkl(name):
    s = pickle.load(open(os.path.join(W, name), 'rb'))
    out = {}
    for r in s['rows']:
        seen = []
        for x in r['keys']:
            if x not in seen:
                seen.append(x)
        out[r['qk']] = seen
    return out


def lists_panel():
    mc = pd.read_parquet(os.path.join(PANEL, 'main_candidates.parquet'))
    mc['molecule'] = mc['molecule'].astype(str)
    out = {}
    for (sc, mol), g in mc.groupby(['scenario', 'molecule']):
        seen = []
        for kk in g.sort_values('rank').candidate_key:
            if kk not in seen:
                seen.append(kk)
        out[(sc, mol)] = seen
    return out


def load_benches():
    b = {
        'v69': (lists_v69(), bf('r14p_v69_anat.csv')),
        'np209': (lists_pkl('web1208_np_scores.pkl'), bf('r14p_np209_anat.csv')),
        'coco36': (lists_pkl('web1208_coco_scores.pkl'), bf('r14p_coco36_anat.csv')),
    }
    pan = pd.read_csv(os.path.join(W, 'r14p_panel_anat2.csv'))
    pl = lists_panel()
    for sc, g in pan.groupby('scenario'):
        b['panel/' + sc] = ({q: v for q, v in pl.items() if q[0] == sc},
                            {(sc, r.qk): (r.truth if isinstance(r.truth, str) else None) for r in g.itertuples()})
    return b


def mrr(lists, truths):
    v = 0.0
    for q, ks in lists.items():
        t = truths.get(q)
        if t and t in ks[:25]:
            v += 1.0 / (ks.index(t) + 1)
    return v / max(1, len(lists))


# ---------------------------------------------------------------- the rule
def make_cls(plant, nonplant):
    def cls(k):
        if k in plant:
            return 'plant'
        if k in nonplant:
            return 'nonplant'
        return 'absent'
    return cls


def apply_rule(lists, cls, max_alt_rank=5, alt_min_refs=0, refs=None):
    out, fires = {}, []
    for q, ks in lists.items():
        if not ks:
            out[q] = ks
            continue
        stop = min(max_alt_rank, len(ks) - 1)
        j = None
        for i in range(1, stop + 1):
            if cls(ks[i]) == 'plant' and (refs is None or refs.get(ks[i], 0) >= alt_min_refs):
                j = i
                break
        if cls(ks[0]) == 'nonplant' and j is not None:
            out[q] = [ks[j]] + [ks[0]] + ks[1:j] + ks[j + 1:]
            fires.append((q, j, ks[0], ks[j]))
        else:
            out[q] = ks
    return out, fires


def score_arm(lists, truths, cls, **kw):
    base = mrr(lists, truths)
    new, fires = apply_rule(lists, cls, **kw)
    m = mrr(new, truths)
    resc = sum(1 for q, j, a, b in fires if truths.get(q) == b)
    brk = sum(1 for q, j, a, b in fires if truths.get(q) == a)
    noop = len(fires) - resc - brk
    return dict(fires=len(fires), resc=resc, brk=brk, noop=noop,
                base=round(base, 4), new=round(m, 4), dm=round(m - base, 5)), new, fires


# ---------------------------------------------------------------- controls
def jitter_a(lists, truths, n_fires, rng, active=None):
    """Same fire count, random lists, random alt in ranks 2-5."""
    qs = [q for q in lists if len(lists[q]) > 1]
    if active is not None:
        qs = [q for q in qs if q in active]
    if not qs or n_fires == 0:
        return 0.0
    pick = rng.choice(len(qs), size=min(n_fires, len(qs)), replace=False)
    out = dict(lists)
    for pi in pick:
        q = qs[pi]
        ks = lists[q]
        j = int(rng.integers(1, min(4, len(ks) - 1) + 1))
        out[q] = [ks[j]] + [ks[0]] + ks[1:j] + ks[j + 1:]
    return mrr(out, truths) - mrr(lists, truths)


def jitter_b(lists, truths, target_fires, rng, lam, active=None):
    """SKILL shape: per-member score jitter on the rank pseudo-score, re-rank top-25, then
    rerun the frozen rule shape (lead=nonplant, alt=first plant in 2-5) on the jittered order."""
    raise NotImplementedError


def jitter_score(lists, truths, lam, rng):
    """Perturb the rank pseudo-score s=-rank with lam*sd(N(0,1)) inside the top 5, re-rank."""
    out = {}
    for q, ks in lists.items():
        n = min(25, len(ks))
        s = -np.arange(n, dtype=float)
        if n > 1 and lam > 0:
            sd = float(np.std(s[:min(5, n)])) or 1.0
            s = s + lam * sd * rng.normal(size=n)
            order = np.argsort(-s, kind='stable')
            out[q] = [ks[i] for i in order] + list(ks[n:])
        else:
            out[q] = list(ks)
    return mrr(out, truths) - mrr(lists, truths)


def jitter_score_fires(lists, lam, rng, cls):
    """fire count of the frozen rule shape applied to a jittered order, used to fit lam."""
    new, fires = apply_rule({q: [ks[i] for i in np.argsort(-(np.arange(min(25, len(ks)), dtype=float)
                                                               + (lam * (float(np.std(-np.arange(min(5, min(25, len(ks))), dtype=float)) or 1.0)
                                                                      * rng.normal(size=min(25, len(ks)))))
                                                               , kind='stable')] + list(ks[min(25, len(ks)):])
                              for q, ks in lists.items()}, cls)
    return len(fires)


if __name__ == '__main__':
    npd = pd.read_parquet(os.path.join(D, 'natural_products.parquet'),
                          columns=['ik14', 'scorer_key', 'kingdoms', 'n_organisms', 'n_references',
                                   'np_pathway', 'np_superclass'])
    genus = pd.read_parquet(os.path.join(D, 'lotus_structure_genus.parquet'))
    plant, nonplant, info = build_sets(npd, genus)
    print('sets', info)
    cls = make_cls(plant, nonplant)
    benches = load_benches()
    print('benches', {k: len(v[0]) for k, v in benches.items()})

    grid = {
        'A5: alt plant in 2-5': dict(max_alt_rank=5),
        'A2: alt plant at rank 2 only': dict(max_alt_rank=2),
        'A3': dict(max_alt_rank=3),
        'A4': dict(max_alt_rank=4),
    }
    summary = {}
    for bn, (L, T) in benches.items():
        summary[bn] = {}
        for gname, kw in grid.items():
            r, _, _ = score_arm(L, T, cls, **kw)
            summary[bn][gname] = r
    print('\n== full-bench price (NP-table classification)')
    for bn, d in summary.items():
        for gname, r in d.items():
            print(f'  {bn:36s} {gname:30s} fires {r["fires"]:3d} resc {r["resc"]:3d} brk {r["brk"]:3d} '
                  f'{r["base"]:.4f}->{r["new"]:.4f} {r["dm"]*100:+.2f}pp')

    # fire anatomy dump for the frozen variant
    anat = {}
    for bn, (L, T) in benches.items():
        _, _, fires = score_arm(L, T, cls, max_alt_rank=5)
        anat[bn] = [dict(q=q, alt_rank=j, lead=a, alt=b, truth=T.get(q),
                         truth_is_alt=(T.get(q) == b), truth_is_lead=(T.get(q) == a)) for q, j, a, b in fires]
    refs = npd.set_index('scorer_key')['n_references'].to_dict()
    for bn, rows in anat.items():
        for r in rows:
            r['lead_refs'] = refs.get(r['lead'])
            r['alt_refs'] = refs.get(r['alt'])
            r['lead_norg'] = int(npd.loc[npd.scorer_key == r['lead'], 'n_organisms'].iloc[0]) if (npd.scorer_key == r['lead']).any() else None
    json.dump(dict(sets=info, price=summary, anatomy=anat),
              open(os.path.join(W, 'r14p_gate.json'), 'w'), indent=1)
    print('\nsaved work/r14p_gate.json')
