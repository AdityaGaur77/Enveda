"""T12_WEIGHTS / A: is the fusion weight vector even able to change the r2w swap?

r2w (kaggle/p531r2w, cell 41) is C2_ARM='a': on ICE-blind lists it swaps the leader with the
same-formula candidate that (i) all 4 neural models score above the leader, (ii) has another metric
key, sorted by `agreed = min_k z_k(c) - z_k(leader)`; `fused = sum_k lam_k (z_k(c) - z_k(leader))`
is only the SECOND sort key (exact-tie break), and lam is never used to gate arm a.

So: sweep lam over the 4-simplex and count lists whose picked challenger (and whose fire set)
changes at all. If it never changes, no refit can move r2w.
"""
import itertools, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import t12w_lib as L

W = Path('analysis/deepseek/work')
SHIP = (0.48, 0.22, 0.16, 0.14)
BAD = frozenset(('', 'C', 'CC', 'CCC'))


def z25(vals):
    """cell 41 _c2_z: ddof 0, finite only, n<2 or sd<1e-9 -> 0, unscored -> nan."""
    a = np.asarray(vals, float)
    ok = np.isfinite(a)
    if ok.sum() < 2:
        return np.full(len(a), np.nan)
    sd = float(a[ok].std())
    if sd < 1e-9:
        return np.where(ok, 0.0, np.nan)
    return np.where(ok, (a - a[ok].mean()) / sd, np.nan)


def arm_a_pool(d, base, top_n=25):
    """Exactly cell 41's arm-a candidate list for one list."""
    o = np.argsort(-base, kind='stable')[:top_n]
    idx = []                                        # dict.fromkeys(L0[:25]) by SMILES
    seen = set()
    for i in o:
        s = d['smi'][int(i)]
        if s not in seen:
            seen.add(s)
            idx.append(int(i))
    smis = [d['smi'][i] for i in idx]
    keys = [d['keys'][i] for i in idx]
    mkeys = [d['mkey'][i] for i in idx]
    raw = {m: np.array([d['S'][m][i] for i in idx], float) for m in L.MODELS}
    Z = {m: z25(raw[m]) for m in L.MODELS}
    lead = 0
    fl = d['formula'][idx[0]]
    pool = []
    if len(smis) < 2 or smis[0] in BAD:
        return None
    for j in range(1, len(smis)):
        s = smis[j]
        if s in BAD or fl is None or d['formula'][idx[j]] != fl:
            continue
        if not all(np.isfinite(raw[m][j]) and np.isfinite(raw[m][lead]) and raw[m][j] > raw[m][lead]
                   for m in L.MODELS):
            continue
        ag, fu = [], []
        for m in L.MODELS:
            zc, zl = Z[m][j], Z[m][lead]
            if not (np.isfinite(zc) and np.isfinite(zl)):
                ag = None
                break
            ag.append(zc - zl)
            fu.append((zc if np.isfinite(zc) else 0.0) - (zl if np.isfinite(zl) else 0.0))
        if ag is None:
            continue
        pool.append(dict(j=j, smi=s, key=mkeys[j], agreed=float(min(ag)), dmarg=np.array(fu)))
    return dict(smis=smis, keys=keys, mkeys=mkeys, lead=lead, pool=pool, tr0=None)


def pick(pool, lam):
    """cell 41 lines 71-84: sort (-agreed, -fused, index) then first key != leader key."""
    if not pool['pool']:
        return None, 0.0
    rows = []
    for p in pool['pool']:
        rows.append((-p['agreed'], -float(p['dmarg'] @ np.asarray(lam, float)), p['j'], p))
    rows.sort(key=lambda t: (t[0], t[1], t[2]))
    for _, _, _, p in rows:
        if p['key'] is not None and p['key'] != pool['mkeys'][0]:
            return p, float(p['dmarg'] @ np.asarray(lam, float))
    return None, 0.0


def main():
    D = L.load()
    # the *pre-swap* final list is not in r5; price on two plausible proxies for its top-25
    grids = {}
    steps = [i / 20 for i in range(21)]
    pts = [p for p in itertools.product(steps, repeat=3) if p[0] + p[1] + p[2] <= 1 + 1e-9]
    G = np.array([(a, b, c, round(1 - a - b - c, 4)) for a, b, c in pts], float)
    extra = np.array([[1, 1, 1, 1], [2, 1, 1, 1], [1, 1, 5, 1], [0, 0, 1, 0], [0, 0, 0, 1],
                      [0.48, 0.22, 1.6, 0.14], [0.48, 0.22, 0.16, 0]], float)
    G = np.vstack([G, extra, (G * 2.5)[:200]])
    res = {}
    for mode in ('san', 'nnpop'):
        rows, tie, npool, npool2, changed, fire_changed = [], 0, 0, 0, 0, 0
        maxdelta = 0.0
        picks = {}
        for d in D:
            base = d['san'] if mode == 'san' else d['nn']
            P = arm_a_pool(d, base)
            if P is None:
                continue
            npool += 1
            if len(P['pool']) >= 2:
                npool2 += 1
                a = sorted([p['agreed'] for p in P['pool']], reverse=True)
                if len(a) > 1 and a[0] == a[1]:
                    tie += 1
            p0, f0 = pick(P, SHIP)
            base_pick = None if p0 is None else (p0['smi'], p0['agreed'])
            picks[d['qk']] = base_pick
            diff = set()
            for lam in G:
                p, _ = pick(P, lam)
                if (None if p is None else p['smi']) != (None if p0 is None else p0['smi']):
                    diff.add(None if p is None else p['smi'])
                # also: does fused ordering differ from agreed ordering anywhere in the pool?
            if diff:
                changed += 1
                rows.append((d['qk'], base_pick, sorted(diff)))
        # net price of the arm-a rule under SHIP (truth must be the challenger, or lead must be truth)
        res[mode] = dict(n_lists=sum(1 for d in D), lists_with_pool=npool,
                         lists_with_2plus_candidates=npool2, exact_agreed_ties=tie,
                         lists_where_any_lam_changes_pick=changed,
                         examples=rows[:6])
        print(mode, res[mode])
    (W / 't12w_armA.json').write_text(json.dumps(res, indent=1))
    print('grid size', len(G))


if __name__ == '__main__':
    main()
