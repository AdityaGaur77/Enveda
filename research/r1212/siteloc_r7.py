"""SITE (r1212): ModiFinder-lite site picking on the R7 leak-free linked bench (sanpier holdout NP families, real train spectra).
For a link A<-B whose generated candidates (B + one/two edits with mass M_A - M_B, at every site) include A's truth:
  1. fragments of B = connected pieces after breaking 1 or 2 bonds (MAGMa-like), ion mass = neutral + H+ + k*H (k -2..2);
  2. B's [M+H]+ peaks explained by fragments (10 mDa);
  3. candidate c maps onto B by substructure (B in c for additions, c in B for removals); 'site' = B atoms that touch the edit;
  4. predicted A spectrum: each explained B peak moves by delta if (share of its explaining fragments that hold the site), else stays;
  5. score(c) = sum_p I_B(p) * [s * A(p + delta) + (1 - s) * A(p)]  (A = sqrt intensities of A's spectrum, 10 mDa).
Compared on targets with >= 2 candidates: top-1 of SITE vs random (mean 1/n) vs sanpier (R7 score_cache) vs SITE+sanpier.
Controls: SITE with A's spectrum taken from a RANDOM other bench molecule (keeps everything but the evidence).
Out: research/r1212/siteloc_r7.json"""
import os, sys, json, pickle, itertools, numpy as np, pandas as pd, pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
RDLogger.DisableLog('rdApp.*')
G = pickle.load(open('research/r1211/r7/gen.pkl', 'rb')); R = pd.DataFrame(G['R']); bench = G['bench'].set_index('key')
H = R[R.hit & (R.n_gen >= 2)].reset_index(drop=True)
keys = set(H.A) | set(H.B) | set(bench.index)
cols = ['inchikey14', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']
pf = pq.ParquetFile('data/train.parquet'); rows = []
for rg in range(pf.metadata.num_row_groups):
    t = pf.read_row_group(rg, columns=cols).to_pandas(); t = t[t.inchikey14.isin(keys) & (t.adduct == '[M+H]+')]
    if len(t): rows.append(t)
S = pd.concat(rows)
SPEC = {}
for k, g in S.groupby('inchikey14'):
    mz = np.concatenate([np.asarray(x, float) for x in g.ms2_mzs]); it = np.concatenate([np.asarray(x, float) / max(np.max(x), 1e-9) for x in g.ms2_normalized_intensities])
    pr = float(np.median(g.precursor_mz)); k_ = mz < pr - 0.5; mz, it = mz[k_], it[k_]
    if len(mz) < 3: continue
    u, inv = np.unique(np.round(mz, 2), return_inverse=True); w = np.zeros(len(u)); np.maximum.at(w, inv, it)
    o = np.argsort(-w)[:60]; SPEC[k] = (u[o], np.sqrt(w[o]) / np.linalg.norm(np.sqrt(w[o])), pr)
HM, PROTON = 1.007825, 1.007276
AM = {}
def frags(m):
    """list of (atom frozenset, ion masses array) for pieces after breaking <= 2 bonds"""
    heavy = [a.GetMass() if False else 0 for a in m.GetAtoms()]
    am = np.array([Chem.GetPeriodicTable().GetMostCommonIsotopeMass(a.GetSymbol()) + a.GetTotalNumHs() * HM for a in m.GetAtoms()])
    out = {}; nb = m.GetNumBonds()
    for r in (1, 2):
        for bs in itertools.combinations(range(nb), r):
            if r == 2 and nb > 70: break
            em = Chem.RWMol(m)
            for b in sorted(bs, reverse=True):
                bd = m.GetBondWithIdx(b); em.RemoveBond(bd.GetBeginAtomIdx(), bd.GetEndAtomIdx())
            for comp in Chem.GetMolFrags(em, asMols=False):
                if len(comp) < 2 or len(comp) == m.GetNumAtoms(): continue
                fs = frozenset(comp)
                if fs not in out: out[fs] = am[list(comp)].sum()
    return [(fs, np.array([v + PROTON + k * HM for k in (-2, -1, 0, 1, 2)])) for fs, v in out.items()]
def a_int(spec, x, tol=0.01):
    mz, w, _ = spec; j = np.abs(mz - x) <= tol; return float(w[j].max()) if j.any() else 0.0
def site_atoms(c, Bm):
    """B atom indices that touch the edit, or None if c and B are not in a substructure relation"""
    if c.GetNumAtoms() >= Bm.GetNumAtoms():
        mt = c.GetSubstructMatch(Bm)
        if not mt: return None
        inv = {ci: bi for bi, ci in enumerate(mt)}; s = set()
        for ci, bi in inv.items():
            if any(n.GetIdx() not in inv for n in c.GetAtomWithIdx(ci).GetNeighbors()): s.add(bi)
        return s or None
    mt = Bm.GetSubstructMatch(c)
    if not mt: return None
    s = set(range(Bm.GetNumAtoms())) - set(mt)          # removed atoms (lighter candidate)
    return s or None
FR = {}
def site_score(cs, A, B, Aspec):
    Bm = Chem.MolFromSmiles(bench.loc[B].smiles); Bs = SPEC[B]; delta = Aspec[2] - Bs[2]
    if B not in FR: FR[B] = frags(Bm)
    F = FR[B]; expl = []
    for p, ib in zip(Bs[0], Bs[1]):
        fs = [f for f, ms in F if np.any(np.abs(ms - p) <= 0.01)]
        if fs: expl.append((p, ib, fs))
    out = []
    for s in cs:
        c = Chem.MolFromSmiles(s); st = site_atoms(c, Bm) if c is not None else None
        if st is None or not expl: out.append(np.nan); continue
        sc = 0.
        for p, ib, fs in expl:
            sh = np.mean([bool(st & f) for f in fs])
            sc += ib * (sh * a_int(Aspec, p + delta) + (1 - sh) * a_int(Aspec, p))
        out.append(sc)
    return np.array(out, float)
SAN = {}
def ik(s):
    m = Chem.MolFromSmiles(s)
    try: return Chem.MolToInchiKey(m)[:14] if m is not None else None
    except Exception: return None
rng = np.random.default_rng(0); allk = [k for k in SPEC]
res = []
for r in H.itertuples():
    if r.A not in SPEC or r.B not in SPEC: continue
    cs = list(r.gen); t = [i for i, s in enumerate(cs) if ik(s) == r.A]
    if not t: continue
    t = t[0]; s1 = site_score(cs, r.A, r.B, SPEC[r.A])
    if np.all(~np.isfinite(s1)): continue
    ctrl = [site_score(cs, r.A, r.B, (SPEC[k][0], SPEC[k][1], SPEC[r.A][2])) for k in rng.choice(allk, 5)]
    san = np.array([SAN.get((r.A, s), np.nan) if isinstance(SAN, dict) else np.nan for s in cs], float)
    res.append(dict(A=r.A, B=r.B, n=len(cs), t=t, site=s1.tolist(), ctrl=[c.tolist() for c in ctrl], san=san.tolist()))
def top1(sc, t):
    sc = np.nan_to_num(np.asarray(sc, float), nan=-1e9); m = sc.max(); w = np.flatnonzero(sc == m)
    return (t in w) / len(w)          # ties shared
out = dict(targets=len(res), median_n=float(np.median([x['n'] for x in res])) if res else 0,
           random=round(float(np.sum([1 / x['n'] for x in res])), 2),
           site=round(float(np.sum([top1(x['site'], x['t']) for x in res])), 2),
           ctrl=round(float(np.mean([np.sum([top1(x['ctrl'][j], x['t']) for x in res]) for j in range(5)])), 2),
           san_cov=int(sum(np.isfinite(x['san']).all() for x in res)))
if out['san_cov']:
    rs = [x for x in res if np.isfinite(x['san']).all()]
    zz = lambda v: (np.asarray(v) - np.mean(v)) / (np.std(v) + 1e-9)
    out['san_sub'] = dict(n=len(rs), san=round(float(np.sum([top1(x['san'], x['t']) for x in rs])), 2),
                          site=round(float(np.sum([top1(x['site'], x['t']) for x in rs])), 2),
                          both=round(float(np.sum([top1(zz(x['san']) + zz(np.nan_to_num(x['site'])), x['t']) for x in rs])), 2),
                          random=round(float(np.sum([1 / x['n'] for x in rs])), 2))
json.dump(dict(summary=out, rows=res), open('research/r1212/siteloc_r7.json', 'w'))
print(json.dumps(out, indent=1))
