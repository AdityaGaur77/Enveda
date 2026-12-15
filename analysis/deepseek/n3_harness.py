"""N3 harness: price single-change rank-1 promotion rules on the r5 clean bench (116 lists).

Ordering = a_lists: 4-V-model neural z-sum (WT) + LAM * z(pop), top 25. That is the transferable
proxy for p531r2b's list order. Nothing is trained. Features are fixed-chemistry (RDKit / magma
BDE fragment kit), never the 4-model vote itself.

Controls: random-jitter (same fire count, random lists, random challenger, 2000 draws) and
within-list feature shuffle (same fire count, refit delta on the fit half).
"""
import sys, pickle, hashlib, numpy as np
sys.path.insert(0, 'research/r1212')
from a_lists import load, rr, after, fz

W = 'analysis/deepseek/work/'
K = 24          # challengers are list indices 1..K
CACHE = W + '_n3_feats.pkl'


def load_r5(lam=0.25):
    return [d for d in load(lam) if d['bench'] == 'r5']


def halves(D):
    return np.array([int(hashlib.md5(d['qk'].encode()).hexdigest(), 16) % 2 for d in D])


# ---------------- features ----------------
def rdkit_feats(smis):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors as M, Descriptors as Desc
    RDLogger.DisableLog('rdApp.*')
    rows = []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        if m is None:
            rows.append(None); continue
        # sugar-like pyranose: 6-ring, 5 C + 1 O, >=3 OH
        sugar = 0
        for ring in m.GetRingInfo().AtomRings():
            if len(ring) == 6:
                syms = [m.GetAtomWithIdx(i).GetSymbol() for i in ring]
                if syms.count('C') == 5 and syms.count('O') == 1:
                    oh = sum(1 for i in ring if m.GetAtomWithIdx(i).GetTotalNumHs() > 0 and
                             any(b.GetOtherAtom(m.GetAtomWithIdx(i)).GetSymbol() == 'O' for b in m.GetAtomWithIdx(i).GetBonds()))
                    if oh >= 3: sugar = 1
        smarts = lambda p: len(m.GetSubstructMatches(Chem.MolFromSmarts(p)))
        rows.append(dict(
            rot=M.CalcNumRotatableBonds(m), rings=M.CalcNumRings(m),
            aro=M.CalcNumAromaticRings(m), ali=M.CalcNumAliphaticRings(m),
            fsp3=M.CalcFractionCSP3(m), tpsa=M.CalcTPSA(m),
            hbd=M.CalcNumHBD(m), hba=M.CalcNumHBA(m),
            stereo=len(Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=False)),
            mw=Desc.MolWt(m), heavy=m.GetNumHeavyAtoms(),
            hetero=sum(1 for a in m.GetAtoms() if a.GetSymbol() not in ('C', 'H')),
            amide=smarts('[NX3][CX3](=[OX1])'), cooh=smarts('[CX3](=O)[OX2H1]'),
            ester=smarts('[CX3](=O)[OX2H0][#6]'), sugar=sugar,
            charge=Chem.GetFormalCharge(m), nP=smarts('[#15]'), nS=smarts('[#16]'),
            nN=smarts('[#7]'), nO=smarts('[#8]'), nHal=smarts('[#9,#17,#35,#53]'),
            spiro=M.CalcNumSpiroAtoms(m), bridge=M.CalcNumBridgeheadAtoms(m),
            satring=M.CalcNumSaturatedRings(m), maxring=max([len(r) for r in m.GetRingInfo().AtomRings()] or [0]),
        ))
    keys = list(rows[0].keys()) if rows and rows[0] else []
    out = {}
    for k in keys:
        out[k] = np.array([np.nan if r is None else r[k] for r in rows], float)
    return out


def magma_feats(D, cl):
    """per-candidate mean over spectra of magma cal/bde/cov1/frac (fixed chemistry, no training)."""
    import pandas as pd
    sys.path.insert(0, 'ext/jnliang__casmi26-scorer-v10-fwdfrag')
    import magma_v2_kit as mk
    c = pd.read_parquet(W + 'r5_pool_cands2_all.parquet', columns=['qk', 'skey', 'smiles'])
    smi = {(a, b): s for a, b, s in zip(c.qk, c.skey, c.smiles)}
    sp = pd.read_parquet(W + 'r5_spectra.parquet').groupby('key')
    frag = {}
    out = {}
    for d in D:
        qk = d['qk']
        try:
            rows = list(sp.get_group(qk).itertuples())
        except KeyError:
            rows = []
        sc = np.zeros((len(d['S']), 4))
        for i, s in enumerate(d['S']):
            if s not in frag:
                try:
                    frag[s] = mk.enumerate_cleavage_v2(s, return_masks=True)
                except Exception:
                    frag[s] = None
            fi = frag[s]
            vals = []
            for r in rows:
                mzs = np.asarray(r.mzs, float); its = np.asarray(r.its, float)
                pol = 1 if 'pos' in str(r.pol) else -1
                vals.append(mk.score_spectrum_magma_v2(mzs, its, float(r.precursor_mz), pol, str(r.adduct), fi))
            sc[i] = np.mean(vals, axis=0) if vals else np.nan
        nf = np.array([len(frag[s]['mass']) if frag[s] else 0 for s in d['S']], float)
        out[qk] = dict(cal=sc[:, 0], bde=sc[:, 1], cov1=sc[:, 2], frac=sc[:, 3], nfrag=nf)
    return out


def build(lam=0.25, use_cache=True):
    import os
    D = load_r5(lam)
    if use_cache and os.path.exists(CACHE):
        F = pickle.load(open(CACHE, 'rb'))
        if set(F) == set(d['qk'] for d in D):
            return D, F
    F = {}
    for d in D:
        f = rdkit_feats(d['S'])
        f['san'] = d['san']; f['pop'] = d['pop']; f['nn'] = d['nn']
        F[d['qk']] = f
    M = magma_feats(D, None)
    for qk in F:
        for k, v in M[qk].items():
            F[qk]['m_' + k] = v
        # scale-free fragment features
        with np.errstate(divide='ignore', invalid='ignore'):
            F[qk]['m_frac_per_frag'] = F[qk]['m_frac'] / np.log1p(F[qk]['m_nfrag'])
    pickle.dump(F, open(CACHE, 'wb'))
    return D, F


# ---------------- rule + price ----------------
def zlist(v):
    v = np.asarray(v, float)
    if not np.isfinite(v).any():
        return np.zeros(len(v))
    return fz(np.nan_to_num(v, nan=np.nanmean(v)))


def promote(D, F, key, delta, sign=1, pick='delta'):
    """Rule: among j in 1..K, take argmax sign*z(f_j)-sign*z(f_0); fire if > delta; move j to rank 1.
    Returns fires list of (qk, j, gain) for all lists (gain 0 when t==0), and total gain."""
    res = []
    for d in D:
        qk = d['qk']
        if key not in F[qk]:
            continue
        z = sign * zlist(F[qk][key])
        if not np.isfinite(z[0]) or len(z) < 2:
            continue
        j = int(np.argmax(z[1:min(K + 1, len(z))])) + 1
        margin = z[j] - z[0]
        if margin > delta:
            res.append((qk, j, after(d, j) - rr(d['t']), d['t']))
    return res


def price(D, res):
    return sum(g for _, _, g, _ in res) / len(D)


def stats(D, res):
    f = len(res)
    hit = sum(1 for _, j, g, t in res if t == j + 1)
    brk = sum(1 for _, j, g, t in res if t == 1)
    return dict(fires=f, rescued=hit, broke=brk, gain=price(D, res))


def pick_delta(D, F, key, sign=1, grid=None, target_nf=None):
    """fit-half delta: maximise fit-half gain (optionally closest to target_nf)."""
    grid = grid if grid is not None else np.unique(np.round(np.arange(0.0, 3.01, 0.1), 2))
    h = halves(D)
    idx = {d['qk']: i for i, d in enumerate(D)}
    n_fit = max(1, int((h == 0).sum()))
    best = None
    for dl in grid:
        r = promote(D, F, key, dl, sign)
        g_fit = sum(g for qk, j, g, t in r if h[idx[qk]] == 0) / n_fit
        nf_fit = sum(1 for qk, _, _, _ in r if h[idx[qk]] == 0)
        score = g_fit
        if best is None or score > best[0]:
            best = (score, dl, nf_fit)
    return best


def jitter(D, nf, draws=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(D)
    out = np.empty(draws)
    for k in range(draws):
        pick = rng.choice(n, size=nf, replace=False)
        g = 0.0
        for i in pick:
            d = D[i]
            j = int(rng.integers(1, min(K, len(d['L']) - 1) + 1))
            g += after(d, j) - rr(d['t'])
        out[k] = g / n
    return out


def shuffled(D, F, key, nf, sign=1, draws=1, seed=1):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(draws):
        F2 = {}
        for d in D:
            f = dict(F[d['qk']])
            z = np.array(f[key], float)
            f[key] = rng.permutation(z)
            F2[d['qk']] = f
        _, dl, _ = pick_delta(D, F2, key, sign)
        vals.append(price(D, promote(D, F2, key, dl, sign)))
    return np.array(vals)
