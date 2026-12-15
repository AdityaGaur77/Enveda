"""SITE scorer for VT (r1212): pick the attachment site among sibling rows (same parent, one edit, different sites) from shifted
fragment peaks (ModiFinder-lite). Works on VT's own consensus format cs = (precursor, mz[], unit-norm sqrt weights[]) from
vt_core.ps_consensus, so it can run inside vt_core.score_one right after the PS term:

    pse = ps_evidence(...); prior = prior + float(_PS['w']) * pse
    # --- SITE (new) ---------------------------------------------------------------------------------------------------
    if _PS is not None and psq and _PS.get('site_w', 0) > 0:
        pid_all = <the same pid array passed to ps_evidence>
        for p in np.unique(pid_all[pse > 0]):
            rows = np.flatnonzero((pid_all == p) & (pse > 0))
            rows = rows[np.argsort(-((fz[rows] - mu) / sd + prior[rows]))][:_PS.get('site_k', 64)]   # bound the work
            if len(rows) < 2: continue
            k = _PS['pk'][int(p)]; psmi = _PS['psmi'][int(p)]                                       # parent SMILES by pid (new map)
            for ad, qs in psq.items():
                ls = _PS['lib'].get((k, ad))
                if ls is None or ad != '[M+H]+': continue
                sc = site_scores(psmi, ls, qs, [smis[j] for j in rows])
                ok = np.isfinite(sc)
                if ok.sum() >= 2 and np.ptp(sc[ok]) > 0:
                    zz = (sc - np.nanmean(sc)) / (np.nanstd(sc) + 1e-9)
                    prior[rows[ok]] += float(_PS['site_w']) * zz[ok]       # mean-zero inside the sibling group
                break
    # ------------------------------------------------------------------------------------------------------------------
Only siblings of one parent are reordered (z-score inside the group), so a parent series never gains or loses as a whole.
Bench (research/r1212/siteloc_stats.json, 63 leak-free targets, median 16 sites): sanpier 15.0 right at top-1, sanpier + 2 z(SITE)
25.0 [17-33], SITE alone 20.9, wrong-spectrum control 13.9, random 7.9. Suggested site_w ~ 1-2 x the sd of VT's own s inside a group.
Run this file to self-test (parity with siteloc_r7 on the R7 bench, using ps_consensus-format spectra)."""
import itertools
import numpy as np
from rdkit import Chem

HM, PROTON, TOL = 1.007825, 1.007276, 0.01
_FR = {}


def _frags(smi):
    """pieces of the parent after breaking 1 or 2 bonds: [(frozenset atoms, ion masses for k*H shifts -2..2)]"""
    if smi in _FR:
        return _FR[smi]
    m = Chem.MolFromSmiles(smi); out = {}
    if m is None:
        _FR[smi] = (None, []); return _FR[smi]
    pt = Chem.GetPeriodicTable()
    am = np.array([pt.GetMostCommonIsotopeMass(a.GetSymbol()) + a.GetTotalNumHs() * HM for a in m.GetAtoms()])
    nb = m.GetNumBonds()
    for r in (1, 2) if nb <= 70 else (1,):            # shortcut: big parents use single cuts only, upgrade if large NPs miss sites
        for bs in itertools.combinations(range(nb), r):
            em = Chem.RWMol(m)
            for b in bs:
                bd = m.GetBondWithIdx(b); em.RemoveBond(bd.GetBeginAtomIdx(), bd.GetEndAtomIdx())
            for comp in Chem.GetMolFrags(em, asMols=False):
                if 2 <= len(comp) < m.GetNumAtoms():
                    fs = frozenset(comp)
                    if fs not in out:
                        out[fs] = am[list(comp)].sum()
    _FR[smi] = (m, [(fs, np.array([v + PROTON + k * HM for k in (-2, -1, 0, 1, 2)])) for fs, v in out.items()])
    return _FR[smi]


def _site(c, pm):
    """parent atom indices touching the edit (addition: parent in c; removal: c in parent), else None"""
    if c.GetNumAtoms() >= pm.GetNumAtoms():
        mt = c.GetSubstructMatch(pm)
        if not mt:
            return None
        inv = {ci: bi for bi, ci in enumerate(mt)}
        s = {bi for ci, bi in inv.items() if any(n.GetIdx() not in inv for n in c.GetAtomWithIdx(ci).GetNeighbors())}
        return s or None
    mt = pm.GetSubstructMatch(c)
    return (set(range(pm.GetNumAtoms())) - set(mt)) or None if mt else None


def _at(cs, x):
    _, mz, w = cs; j = np.abs(mz - x) <= TOL
    return float(w[j].max()) if j.any() else 0.0


def site_scores(parent_smi, parent_cs, query_cs, cand_smis):
    """score per candidate (nan = no substructure relation to the parent / nothing explained). Higher = better site."""
    pm, F = _frags(parent_smi)
    out = np.full(len(cand_smis), np.nan)
    if pm is None or not F:
        return out
    delta = query_cs[0] - parent_cs[0]
    expl = []
    for p, ib in zip(parent_cs[1], parent_cs[2]):
        fs = [f for f, ms in F if np.any(np.abs(ms - p) <= TOL)]
        if fs:
            expl.append((ib, _at(query_cs, p + delta), _at(query_cs, p), fs))
    if not expl:
        return out
    for i, s in enumerate(cand_smis):
        c = Chem.MolFromSmiles(s); st = _site(c, pm) if c is not None else None
        if st is None:
            continue
        out[i] = sum(ib * (sh * a_sh + (1 - sh) * a_un) for ib, a_sh, a_un, fs in expl
                     for sh in [np.mean([bool(st & f) for f in fs])])
    return out


if __name__ == '__main__':      # parity self-test on the R7 bench with ps_consensus-format spectra
    import pickle, sys, pandas as pd, pyarrow.parquet as pq
    sys.path.insert(0, 'analysis/outside/vt_files')
    from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')
    import importlib.util
    spec = importlib.util.spec_from_file_location('vtc', 'analysis/outside/vt_files/vt_core.py'); vtc = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(vtc); cons = vtc.ps_consensus
    except Exception as e:      # vt_core imports kit modules; fall back to a copy of ps_consensus
        print('vt_core import failed, using local copy:', repr(e)[:80])
        def cons(rows):
            prec = float(np.median([r[0] for r in rows])); acc = {}
            for _, mz, it in rows:
                mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64); ok = (mz < prec - 1.5) & (it > 0)
                if not ok.any(): continue
                mz, it = mz[ok], np.sqrt(it[ok] / it[ok].max())
                for b, v in zip(np.round(mz / 0.01).astype(np.int64), it): acc[b] = acc.get(b, 0.0) + float(v)
            if len(acc) < 3: return None
            b = np.array(sorted(acc)); v = np.array([acc[x] for x in b]); keep = np.sort(np.argsort(-v)[:60]); b, v = b[keep], v[keep]
            return prec, b * 0.01, v / np.linalg.norm(v)
    G = pickle.load(open('research/r1211/r7/gen.pkl', 'rb')); R = pd.DataFrame(G['R']); bench = G['bench'].set_index('key')
    H = R[R.hit & (R.n_gen >= 2)]; keys = set(H.A) | set(H.B)
    cols = ['inchikey14', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']
    pf = pq.ParquetFile('data/train.parquet'); S = []
    for rg in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(rg, columns=cols).to_pandas(); t = t[t.inchikey14.isin(keys) & (t.adduct == '[M+H]+')]
        if len(t): S.append(t)
    S = pd.concat(S); CS = {k: cons([(r.precursor_mz, r.ms2_mzs, r.ms2_normalized_intensities) for r in g.itertuples()]) for k, g in S.groupby('inchikey14')}
    def ik(s):
        m = Chem.MolFromSmiles(s)
        try: return Chem.MolToInchiKey(m)[:14] if m is not None else None
        except Exception: return None
    hit = rnd = n = 0
    for r in H.itertuples():
        if CS.get(r.A) is None or CS.get(r.B) is None: continue
        cs = list(r.gen); t = [i for i, s in enumerate(cs) if ik(s) == r.A]
        if not t: continue
        sc = site_scores(bench.loc[r.B].smiles, CS[r.B], CS[r.A], cs)
        if not np.isfinite(sc).any(): continue
        sc = np.nan_to_num(sc, nan=-1e9); w = np.flatnonzero(sc == sc.max()); hit += (t[0] in w) / len(w); rnd += 1 / len(cs); n += 1
    print(f'self-test (ps_consensus spectra): targets {n}  SITE top-1 {hit:.1f}  random {rnd:.1f}')
    assert n >= 40 and hit > 1.5 * rnd, 'SITE should clearly beat random on the R7 bench'
