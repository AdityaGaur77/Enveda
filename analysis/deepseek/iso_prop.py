"""Idea test: can UNTRAINED, connectivity-dependent fragment evidence separate same-formula isomers better than
plain explained-intensity coverage?

Score `prop` = intensity-propensity F1:
  - enumerate 1-bond and 2-bond bond-cleavage pieces of the candidate (neutral masses, same convention as
    analysis/formula_eval/frag_rescore.py),
  - give each cleavage a *chemical facility* weight from the local bond environment (ring / bond order /
    heteroatom / aromatic-sp2 / sp3), so each predicted fragment carries a predicted relative intensity,
  - match peaks (carrier + H shifts, 5 mDa) and combine observed-intensity coverage (recall = what MetFrag does)
    with predicted-intensity coverage (precision = what MetFrag does NOT do) as an F1.
Candidates with identical fragment-mass sets (positional isomers) still get different scores, and candidates that
predict many never-observed fragments are penalised.

Bench: work/isobench/bench.json (1,475 molecules; truth + up to 30 documentation-ranked same-formula PubChem
rivals; single-candidate molecules dropped by the evaluator). Leak-free by construction: rivals are chosen by
documentation counts only, and nothing in this script is trained.

Writes analysis/deepseek/work/iso_prop_scores.json, iso_prop_summary.json; prints the MRR table and margin precision.

py -3.14 -X utf8 analysis/deepseek/iso_prop.py
"""
from __future__ import annotations

import json
import math
import os
import time
from multiprocessing import Pool, cpu_count

import numpy as np

ROOT = r'C:\Users\adity\Downloads\Enveda'
B = os.path.join(ROOT, 'work', 'isobench')
W = os.path.join(ROOT, 'analysis', 'deepseek', 'work')
TOL = 0.005
SHIFTS = tuple(range(-2, 4))
H = 1.00782503207
E = 0.00054857990
PROTON = H - E
AMU = {'C': 12.0, 'H': 1.00782503207, 'N': 14.0030740048, 'O': 15.9949146196, 'P': 30.97376163,
       'S': 31.97207100, 'F': 18.99840322, 'Cl': 34.96885268, 'Br': 78.9183371, 'I': 126.904473,
       'Na': 22.9897692809, 'K': 38.96370668, 'Si': 27.9769265325, 'B': 11.0093054, 'Se': 79.9165213}
NH4 = AMU['N'] + 4 * H
FORMATE = AMU['C'] + 2 * H + 2 * AMU['O']
CARRIERS = {
    '[M+H]+': (PROTON,), '[M-H2O+H]+': (PROTON,), '[M-2H2O+H]+': (PROTON,),
    '[M+NH4]+': (PROTON, NH4 - E), '[M+Na]+': (PROTON, AMU['Na'] - E),
    '[M+K]+': (PROTON, AMU['K'] - E),
    '[M-H]-': (-PROTON,), '[M-H2O-H]-': (-PROTON,), '[M+CH2O2-H]-': (-PROTON, FORMATE - PROTON),
    '[M+Cl]-': (-PROTON, AMU['Cl'] + E),
}
PROCS = max(1, min(7, cpu_count() - 1))


def carriers(adduct, mode):
    c = CARRIERS.get(adduct)
    if c is not None:
        return c
    return (-PROTON,) if (str(adduct).endswith('-') or mode == -1) else (PROTON,)


_W = {}


def _init():
    from rdkit import RDLogger, Chem
    RDLogger.DisableLog('rdApp.*')
    _W['Chem'] = Chem


def bond_weight(atom_a, atom_b, bond):
    """Chemical facility of cleaving this heavy-atom bond (0 = never, 1 = very facile)."""
    if bond.GetBondTypeAsDouble() >= 2:
        return 0.05
    if bond.IsInRing():
        return 0.08
    het = {'O', 'N', 'S', 'P'}
    sa, sb = atom_a.GetSymbol(), atom_b.GetSymbol()
    sp2a = atom_a.GetIsAromatic() or atom_a.GetHybridization().name in ('SP2', 'SP')
    sp2b = atom_b.GetIsAromatic() or atom_b.GetHybridization().name in ('SP2', 'SP')
    if sa in het or sb in het:
        return 1.0 if (sp2b if sa in het else sp2a) else 0.9
    if sp2a or sp2b:
        return 0.8
    return 0.4


def cand_features(smi):
    """(sorted neutral fragment masses, predicted relative intensity, n distinct fragments) or None."""
    Chem = _W['Chem']
    try:
        m = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi else None
    except Exception:
        m = None
    if m is None or m.GetNumAtoms() == 0:
        return None
    pt = Chem.GetPeriodicTable()
    n = m.GetNumAtoms()
    mass = np.empty(n)
    for a in m.GetAtoms():
        s = a.GetSymbol()
        am = AMU.get(s)
        if am is None:
            am = pt.GetMostCommonIsotopeMass(s)
        mass[a.GetIdx()] = am + a.GetTotalNumHs() * H
    bonds = []
    for b in m.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bonds.append((i, j, bond_weight(m.GetAtomWithIdx(i), m.GetAtomWithIdx(j), b)))
    nb = len(bonds)
    fm_l, fi_l = [], []
    for i in range(nb):
        a, b, w = bonds[i]
        fm_l += [mass[a], mass[b]]
        fi_l += [w, w]
    two = nb <= 48
    for i in range(nb if two else 0):
        for j in range(i + 1, nb):
            cut_i, cut_j = i, j
            parent = list(range(n))

            def find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            for e in range(nb):
                if e == cut_i or e == cut_j:
                    continue
                u, v = bonds[e][0], bonds[e][1]
                ru, rv = find(u), find(v)
                if ru != rv:
                    parent[ru] = rv
            comp = {}
            for x in range(n):
                comp.setdefault(find(x), []).append(x)
            if len(comp) < 2:
                continue
            ww = 0.45 * math.sqrt(max(bonds[i][2], 1e-3) * max(bonds[j][2], 1e-3))
            for atoms in comp.values():
                fm_l.append(float(mass[atoms].sum()))
                fi_l.append(ww)
    if not fm_l:
        return None
    fm = np.array(fm_l)
    fi = np.array(fi_l)
    o = np.argsort(fm)
    fm, fi = fm[o], fi[o]
    um, ui, s = [], [], 0
    while s < len(fm):
        e = s + 1
        while e < len(fm) and fm[e] - fm[s] <= 1e-4:
            e += 1
        um.append(float(fm[s:e].mean()))
        ui.append(float(fi[s:e].max()))
        s = e
    um = np.array(um)
    ui = np.array(ui)
    return um, ui / ui.sum(), len(um)


def score_one(args):
    smis, spectra = args
    preps = []
    for s in spectra:
        mz = np.asarray(s['mz'], float)
        it = np.asarray(s['it'], float)
        ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
        mz, it = mz[ok], it[ok]
        if len(mz) == 0:
            continue
        w = np.sqrt(it)
        order = np.argsort(mz)
        preps.append((mz[order], w[order] / w.sum(),
                      carriers(s['adduct'], 1 if s['mode'] == 'positive' else -1)))
    out = {}
    for smi in smis:
        f = cand_features(smi)
        if f is None or not preps:
            out[smi] = (0.0, 0)
            continue
        fm, pn, nfrag = f
        cov_l, prec_l = [], []
        for mz, ow, cars in preps:
            matched_frag = np.zeros(len(fm), bool)
            matched_peak = np.zeros(len(mz), bool)
            for car in cars:
                for dh in SHIFTS:
                    shift = car + dh * H
                    # a fragment fm matches an observed peak at fm + shift
                    idx = np.searchsorted(fm, mz - shift)
                    for k in (-1, 0):
                        kk = np.clip(idx + k, 0, len(fm) - 1)
                        hit = np.abs((fm[kk] + shift) - mz) <= TOL
                        if hit.any():
                            matched_frag[kk[hit]] = True
                            matched_peak |= hit
            cov_l.append(float(ow @ matched_peak))
            prec_l.append(float(pn[matched_frag].sum()))
        c = float(np.mean(cov_l))
        p = float(np.mean(prec_l))
        f1 = 2 * c * p / (c + p) if (c + p) > 0 else 0.0
        out[smi] = (f1, nfrag)
    return out


def z(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.zeros_like(v)
    sd = v[ok].std(ddof=1)
    o = (v - v[ok].mean()) / sd if sd > 0 else np.zeros_like(v)
    o[~ok] = 0
    return o


def rr(s, ti):
    s = np.nan_to_num(np.asarray(s, float), nan=-1e9)
    t = s[ti]
    return 1 / (1 + int((s > t).sum() + (s[np.arange(len(s)) != ti] == t).sum()))


def main():
    t0 = time.time()
    mols = json.load(open(os.path.join(B, 'bench.json')))
    jobs = [([c['smiles'] for c in m['cands']],
             [dict(mz=s['mz'], it=s['it'], adduct=s['adduct'], mode=s['mode']) for s in m['spectra']])
            for m in mols]
    with Pool(PROCS, initializer=_init) as P:
        res = P.map(score_one, jobs, chunksize=2)
    scores = {'prop': {}, 'nfrag': {}}
    for m, r in zip(mols, res):
        scores['prop'][m['mid']] = {k: v[0] for k, v in r.items()}
        scores['nfrag'][m['mid']] = {k: v[1] for k, v in r.items()}
    json.dump(scores, open(os.path.join(W, 'iso_prop_scores.json'), 'w'))
    print('scored', len(res), 'molecules in', round(time.time() - t0), 's', flush=True)

    MF = json.load(open(os.path.join(B, 'scores_metfrag.json')))
    libs = sorted({m['lib'] for m in mols})
    rows = []
    for m in mols:
        if len(m['cands']) < 2:
            continue
        ti = next(k for k, c in enumerate(m['cands']) if c['truth'])
        pop = np.array([c['pop'] for c in m['cands']], float)
        pop = np.nan_to_num(pop, nan=np.nanmin(pop) if np.isfinite(pop).any() else 0.0)
        vec = lambda d: np.array([np.nan if d.get(c['smiles']) is None else d[c['smiles']]
                                  for c in m['cands']], float)
        mf = vec(MF['metfrag'][m['mid']])
        pr = vec(scores['prop'][m['mid']])
        nf = vec(scores['nfrag'][m['mid']])
        rows.append(dict(lib=m['lib'], mid=m['mid'], ti=ti, pop=pop, mf=mf, pr=pr,
                         cap=mf / np.log1p(np.maximum(nf, 1.0))))
    print('evaluated molecules', len(rows))

    def table(scorers):
        print(f"{'scorer':26s}" + ''.join(f'{l[:9]:>10s}' for l in libs) + f"{'ALL':>8s}  n2>1")
        for name, fn in scorers:
            row, allr, n21 = [], [], 0
            for lib in libs:
                rs = [rr(fn(r), r['ti']) for r in rows if r['lib'] == lib]
                row.append(np.mean(rs))
                allr += rs
            for r in rows:  # a swap only pays if truth is at rank 2 under the pop leader
                lead = int(np.nanargmax(r['pop']))
                s = fn(r) * -1
                rk = 1 + int((s > s[r['ti']]).sum())
                n21 += int(rk == 2 and r['ti'] != lead)
            print(f'{name:26s}' + ''.join(f'{x:10.4f}' for x in row) + f'{np.mean(allr):8.4f}  {n21:4d}')

    Z = lambda r, k: z(r[k])
    table([
        ('pop', lambda r: r['pop']),
        ('metfrag', lambda r: r['mf']),
        ('prop', lambda r: r['pr']),
        ('pop+0.5*prop', lambda r: Z(r, 'pop') + 0.5 * Z(r, 'pr')),
        ('pop+1.0*prop', lambda r: Z(r, 'pop') + 1.0 * Z(r, 'pr')),
        ('pop+2.0*prop', lambda r: Z(r, 'pop') + 2.0 * Z(r, 'pr')),
        ('pop+1.0*metfrag', lambda r: Z(r, 'pop') + 1.0 * Z(r, 'mf')),
        ('pop+1.0*mf+0.5*pr', lambda r: Z(r, 'pop') + Z(r, 'mf') + 0.5 * Z(r, 'pr')),
        ('pop+1.0*metfrag_cap', lambda r: Z(r, 'pop') + Z(r, 'cap')),
        ('pop+1.0*mf+0.5*cap', lambda r: Z(r, 'pop') + Z(r, 'mf') + 0.5 * Z(r, 'cap')),
    ])

    print('\nmargin analysis: candidate with the best fragment score replaces the pop leader when it wins by margin')
    for name, key in (('metfrag', 'mf'), ('prop', 'pr'), ('mf+0.5prop', 'mix')):
        for thr in (0.5, 1.0, 1.5, 2.0):
            fire = win = 0
            for r in rows:
                s = (z(r['mf']) + 0.5 * z(r['pr'])) if key == 'mix' else z(r[key])
                lead = int(np.nanargmax(r['pop']))
                best = int(np.nanargmax(s))
                if best == lead or s[best] - s[lead] < thr:
                    continue
                fire += 1
                win += int(best == r['ti'])
            print(f'  {name:12s} margin>{thr:.1f}: fires {fire:4d} ({fire / len(rows):5.1%})  '
                  f'precision {(win / fire if fire else float("nan")):.3f}  '
                  f'dRR/move {(2 * (win / fire) - 1 if fire else float("nan")):+.3f}')

    rk = []
    for r in rows:
        lead = int(np.nanargmax(r['pop']))
        s = r['pop'] * -1
        rk.append(1 + int((s > s[r['ti']]).sum()))
    rk = np.array(rk)
    print('\ntruth rank under the pop prior: top1 %.3f  top2 %.3f  top5 %.3f' %
          ((rk == 1).mean(), (rk <= 2).mean(), (rk <= 5).mean()))
    d = np.where(rk == 1, 0.0, np.where(rk == 2, 0.5, 0.0))
    print('oracle dMRR if every pop-rank-2 truth moved to 1: %+.4f' % d.mean())
    json.dump(dict(molecules=len(rows), oracle_rank2=float(d.mean()),
                   pop_top1=float((rk == 1).mean())),
              open(os.path.join(W, 'iso_prop_summary.json'), 'w'))


if __name__ == '__main__':
    main()
