"""Per (molecule, candidate, parent) analog + site-localization features -> work/siteloc/feats{tag}.parquet.

Candidates: the top T (default 20) of each molecule's fixed hardbench list by the baseline score A.
For each frozen parent P (parents{tag}.parquet, best query/library spectrum pair, delta = prec_query - prec_parent):
  tani    Morgan r2 2048 Tanimoto(C, P)
  mcs     MCS atoms / max(atoms C, atoms P)   (own RDKit rdFMCS call, elements, bond order, rings-only, 1 s timeout)
  edit atoms of C: C atoms outside the MCS, plus MCS atoms whose parent atom has a neighbour outside the MCS
          (deletion sites).
  site evidence (only if |delta| > 0.5 Da): each query peak (top 30, precursor region removed) is
          U  = matches a parent peak at the same m/z (tol 0.02) and not at m/z - delta,
          S  = matches a parent peak at m/z - delta and not at the same m/z (ambiguous / unmatched peaks skipped).
          The candidate's <=2-bond-cleavage fragments (own enumerator that tracks edit atoms; MetFrag-lite style with
          H shifts -2..+3 and the adduct's charge carriers, tol 0.01 Da) that explain the peak give p = share of
          explaining fragment masses that contain an edit atom. Consistency per peak: S -> 2p-1, U -> 1-2p,
          0 if no fragment explains the peak. site = intensity-weighted mean over the U/S peaks;
          site_S / site_U = the same over S / U peaks only; nU, nS, wS (S-share of U+S intensity).

fiora_venv python -I -X utf8 analysis/siteloc/features.py [--tag _pilot] [--T 20] [--procs 12]
"""
import argparse
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from numba import njit

ROOT = 'C:/Users/adity/Downloads/Enveda'
OUT = f'{ROOT}/work/siteloc'
HB = f'{ROOT}/work/hardbench'
sys.path.insert(0, f'{ROOT}/analysis/hardbench/vendor')
sys.path.insert(0, f'{ROOT}/analysis/siteloc')
import frag_rescore as fr  # noqa: E402  (constants only: atom masses, charge carriers)
from retrieve import prep  # noqa: E402

PTOL = 0.02
FTOL = 0.01
HSH = np.arange(-2, 4)


@njit(cache=True)
def _find(par, a):
    while par[a] != a:
        par[a] = par[par[a]]
        a = par[a]
    return a


@njit(cache=True)
def enum_edit(w, ed, ea, eb, max_breaks):
    """Masses and edit-atom counts of all pieces after removing 1..max_breaks bonds."""
    n = len(w); nb = len(ea)
    cap = 2 * nb + (3 * nb * (nb - 1)) // 2 + 4
    om = np.empty(cap, np.float64); oe = np.empty(cap, np.int64)
    par = np.empty(n, np.int64); am = np.empty(n, np.float64); ae = np.empty(n, np.int64)
    rem = np.zeros(nb, np.bool_)
    c = 0
    for i in range(nb):
        for j in range(i, nb):
            if j > i and max_breaks < 2:
                break
            rem[i] = True; rem[j] = True
            for a in range(n):
                par[a] = a; am[a] = 0.0; ae[a] = 0
            ncomp = n
            for e in range(nb):
                if rem[e]:
                    continue
                ra = _find(par, ea[e]); rb = _find(par, eb[e])
                if ra != rb:
                    par[ra] = rb; ncomp -= 1
            if ncomp >= 2:
                for a in range(n):
                    r = _find(par, a); am[r] += w[a]; ae[r] += ed[a]
                for a in range(n):
                    if par[a] == a and c < cap:
                        om[c] = am[a]; oe[c] = ae[a]; c += 1
            rem[i] = False; rem[j] = False
    return om[:c], oe[:c]


def mol_arrays(m):
    w = np.empty(m.GetNumAtoms(), np.float64)
    pt = None
    for a in m.GetAtoms():
        s = a.GetSymbol(); am = fr.AMU.get(s)
        if am is None:
            from rdkit import Chem
            pt = pt or Chem.GetPeriodicTable(); am = pt.GetMostCommonIsotopeMass(s)
        w[a.GetIdx()] = am + a.GetTotalNumHs() * fr.H
    ea = np.array([b.GetBeginAtomIdx() for b in m.GetBonds()], np.int64)
    eb = np.array([b.GetEndAtomIdx() for b in m.GetBonds()], np.int64)
    return w, ea, eb


def edit_atoms(c, p, timeout):
    from rdkit import Chem
    from rdkit.Chem import rdFMCS
    r = rdFMCS.FindMCS([c, p], timeout=timeout, atomCompare=rdFMCS.AtomCompare.CompareElements,
                       bondCompare=rdFMCS.BondCompare.CompareOrder, ringMatchesRingOnly=True, completeRingsOnly=True)
    nat = r.numAtoms
    ed = np.ones(c.GetNumAtoms(), np.int64)
    if nat == 0 or not r.smartsString:
        return ed, 0.0, bool(r.canceled)
    q = Chem.MolFromSmarts(r.smartsString)
    mc = c.GetSubstructMatch(q); mp = p.GetSubstructMatch(q)
    if not mc or not mp:
        return ed, nat / max(c.GetNumAtoms(), p.GetNumAtoms()), bool(r.canceled)
    inp = set(mp)
    for ci, pi in zip(mc, mp):
        ed[ci] = 0
        if any(nb.GetIdx() not in inp for nb in p.GetAtomWithIdx(pi).GetNeighbors()):
            ed[ci] = 1
    return ed, nat / max(c.GetNumAtoms(), p.GetNumAtoms()), bool(r.canceled)


def classify(qmz, qw, pmz, delta):
    """U / S labels of query peaks against parent peaks (0 none/ambiguous, 1 U, 2 S)."""
    lab = np.zeros(len(qmz), np.int8)
    if len(pmz) == 0:
        return lab
    for i, x in enumerate(qmz):
        u = np.any(np.abs(pmz - x) <= PTOL)
        s = np.any(np.abs(pmz - (x - delta)) <= PTOL)
        if u and not s:
            lab[i] = 1
        elif s and not u:
            lab[i] = 2
    return lab


def site_score(fm, fe, qmz, qw, lab, carriers):
    """Consistency of the candidate's edit-tagged fragments with the U/S peak labels."""
    k = lab > 0
    if not k.any():
        return np.nan, np.nan, np.nan
    ion = (fm[:, None, None] + HSH[None, :, None] * fr.H + np.asarray(carriers)[None, None, :])
    ion = ion.reshape(len(fm), -1)
    order = None
    cons = np.zeros(len(qmz));
    for i in np.where(k)[0]:
        hit = np.any(np.abs(ion - qmz[i]) <= FTOL, axis=1)
        if not hit.any():
            continue
        m = np.round(fm[hit], 3); e = fe[hit] > 0
        ue = np.unique(m[e]); un = np.unique(m[~e])
        p = len(ue) / (len(ue) + len(un))
        cons[i] = (2 * p - 1) if lab[i] == 2 else (1 - 2 * p)
    w = qw
    tot = float(w[k].sum())
    s_all = float((w[k] * cons[k]).sum() / tot)
    kS, kU = lab == 2, lab == 1
    sS = float((w[kS] * cons[kS]).sum() / w[kS].sum()) if kS.any() else np.nan
    sU = float((w[kU] * cons[kU]).sum() / w[kU].sum()) if kU.any() else np.nan
    return s_all, sS, sU


_C = {}


def job(J):
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    mid, cands, parents, qspecs, adduct = J
    carriers = fr.CARRIERS.get(adduct, (fr.PROTON,) if '+' in adduct[-2:] else (-fr.PROTON,))
    out = []
    t0 = time.time()
    cm = {}
    for pid, smi in cands:
        m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        cm[pid] = m
    cfp = {pid: gen.GetFingerprint(m) for pid, m in cm.items() if m is not None}
    for P in parents:
        pm = Chem.MolFromSmiles(P['psmiles'])
        if pm is None:
            continue
        pfp = gen.GetFingerprint(pm)
        qmz, qw = qspecs[P['qspec']]
        delta = P['delta']
        lab = classify(qmz, qw, P['pmz'], delta) if abs(delta) > 0.5 else np.zeros(len(qmz), np.int8)
        nU, nS = int((lab == 1).sum()), int((lab == 2).sum())
        wS = float(qw[lab == 2].sum() / max(qw[lab > 0].sum(), 1e-12)) if (lab > 0).any() else np.nan
        for pid, m in cm.items():
            row = dict(mid=mid, pid=pid, prank=P['prank'], modcos=P['modcos'], delta=delta, nU=nU, nS=nS, wS=wS)
            if m is None:
                out.append(row); continue
            row['tani'] = DataStructs.TanimotoSimilarity(cfp[pid], pfp)
            try:
                ed, mcs, canc = edit_atoms(m, pm, 1)
            except Exception:
                ed, mcs, canc = np.ones(m.GetNumAtoms(), np.int64), np.nan, True
            row['mcs'] = mcs; row['mcs_timeout'] = canc; row['n_edit'] = int(ed.sum()); row['n_atoms'] = m.GetNumAtoms()
            if (lab > 0).any():
                w, ea, eb = mol_arrays(m)
                mb = 2 if len(ea) <= 100 else 1
                fm, fe = enum_edit(w, ed, ea, eb, mb)
                fm = np.concatenate([[w.sum()], fm]); fe = np.concatenate([[int(ed.sum())], fe])
                s, sS, sU = site_score(fm, fe, qmz, qw, lab, carriers)
                row.update(site=s, site_S=sS, site_U=sU)
            out.append(row)
    return out, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default=''); ap.add_argument('--T', type=int, default=20)
    ap.add_argument('--procs', type=int, default=12); ap.add_argument('--minsim', type=float, default=0.2)
    a = ap.parse_args()
    t0 = time.time()
    R = pd.read_parquet(f'{OUT}/parents{a.tag}.parquet')
    R = R[R.modcos >= a.minsim]
    Bs = pd.read_parquet(f'{OUT}/baseline.parquet')
    C = pd.read_parquet(f'{HB}/bench_hard.parquet', columns=['mid', 'pid', 'smiles', 'key'])
    Bs = Bs.merge(C, on=['mid', 'pid'])
    Bs = Bs[Bs.mid.isin(set(R.mid))]
    Bs = Bs.sort_values(['mid', 'A'], ascending=[True, False])
    top = Bs.groupby('mid').head(a.T)
    S = pd.read_parquet(f'{HB}/bench_hard_spectra.parquet', columns=['mid', 'spec', 'adduct', 'prec', 'mz', 'it'])
    S = S[S.mid.isin(set(R.mid))].set_index(['mid', 'spec'])
    L = np.load(f'{OUT}/lib.npz'); off, lmz = L['off'], L['mz']
    jobs = []
    for mid, g in R.groupby('mid'):
        ps, qs = [], {}
        for r in g.itertuples():
            lo, hi = off[r.lrow], off[r.lrow + 1]
            ps.append(dict(prank=r.prank, modcos=r.modcos, delta=r.delta, psmiles=r.psmiles, qspec=r.qspec,
                           pmz=lmz[lo:hi].astype(np.float64)))
            if r.qspec not in qs:
                s = S.loc[(mid, r.qspec)]
                mz, w = prep(s.mz, s.it, s.prec)
                qs[r.qspec] = (mz.astype(np.float64), w.astype(np.float64))
                ad = s.adduct
        cg = top[top.mid == mid]
        jobs.append((mid, list(zip(cg.pid, cg.smiles)), ps, qs, ad))
    del L, lmz
    print('jobs', len(jobs), 'prep', round(time.time() - t0), 's', flush=True)
    jobs.sort(key=lambda j: -len(j[1]) * len(j[2]))
    rows, tt = [], []
    with Pool(a.procs) as pool:
        for i, (o, dt) in enumerate(pool.imap_unordered(job, jobs, chunksize=1)):
            rows += o; tt.append(dt)
            if i % 100 == 0:
                print(i, 'done', round(time.time() - t0), 's, mean job', round(float(np.mean(tt)), 2), 's', flush=True)
    F = pd.DataFrame(rows)
    F.to_parquet(f'{OUT}/feats{a.tag}.parquet')
    print('rows', len(F), 'time', round(time.time() - t0), 's; mcs timeouts', float(F.mcs_timeout.mean()))


if __name__ == '__main__':
    main()
