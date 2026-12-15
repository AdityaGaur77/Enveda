"""R13_FX step 1+2: failure anatomy of the v69 bench (195 leak-free NP mols, old-pipeline top-25 lists)
into buckets (a) truth r1, (b) r2-5, (c) r6-25, (d) absent same-formula leader, (e) absent wrong-formula
leader (truth formula mass-reachable), (f) absent + truth not in COCONUT; then per-bucket separating
signals (AUC with shuffled-label control). Writes work/r13_feats.parquet + prints tables.
"""
import pickle, hashlib
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors as rmd
RDLogger.DisableLog('rdApp.*')

W = Path('analysis/deepseek/work')
ROOT = Path('.')

# adduct -> (delta vs precursor m/z to get NEUTRAL mass): neutral = prec + d
ADD = {
    '[M+H]+':      -1.007276,
    '[M+Na]+':     -22.989218,
    '[M+NH4]+':    -18.033823,
    '[M+K]+':      -38.963158,
    '[M-H2O+H]+':  -1.007276 + 18.010565,
    '[M-2H2O+H]+': -1.007276 + 2 * 18.010565,
    '[M-H]-':      +1.007276,
    '[M+Cl]-':     -34.968853,
    '[M+CH2O2-H]-': -1.007276 + 44.997654,   # formate adduct: [M+HCOO]-
    '[M+CH3COO-H]-': -1.007276 + 59.013304,  # acetate adduct
}
FC_MASSES = dict(C=12., H=1.00782503223, N=14.00307400443, O=15.99491461957,
                 S=31.9720711744, P=30.97376199842, F=18.99840316273,
                 Cl=34.968852682, Br=78.9183376, I=126.9044719, Si=27.976926535)

def fmass(formula):
    import re
    parts = re.findall(r"([A-Z][a-z]?)(\d*)", formula)
    if not parts or ''.join(a + b for a, b in parts) != formula or any(a not in FC_MASSES for a, b in parts):
        return None
    return sum(FC_MASSES[a] * int(b or 1) for a, b in parts)

def z(v):
    v = np.asarray(v, float); ok = np.isfinite(v)
    v = np.where(ok, v, np.nanmean(v) if ok.any() else 0.0); s = v.std()
    return (v - v.mean()) / s if s > 0 else v * 0

q = pd.read_parquet(W / 'web1208_v69_q.parquet').set_index('key')
c = pd.read_parquet(W / 'web1208_v69_cands.parquet')
S = {x['qk']: x for x in pickle.load(open(W / 'web1208_v69_scores.pkl', 'rb'))['rows']}
P = {x['qk']: x for x in pickle.load(open(W / 'web1208_np_scores.pkl', 'rb'))['rows']}
SP = pd.read_parquet(W / 'web1208_np_spectra.parquet')
rk = pd.concat([pd.read_parquet(ROOT / f'work/out_v69-fair{k}/rank_rows.parquet').assign(shard=k) for k in range(3)])
libmax = rk.groupby(rk.key.astype(str)).lib_max.max().to_dict()   # molecule's best library match

SC = ('v10', 'v9', 'cp', 'v11', 'san')

rows = []
for qk, g in c.groupby('qk'):
    g = g.sort_values('final_rank')
    L = list(g.smiles)
    keys = list(g.skey)
    tr = g[g.is_truth == 1]
    trank = int(tr.final_rank.iloc[0]) if len(tr) else 0
    tkey = qk
    x = S[qk]
    pos = {str(s_): i for i, s_ in enumerate(x['smiles'])}
    try:
        o = [pos[s_] for s_ in L]
    except KeyError:
        continue
    Z = {a: np.asarray(x[a], float)[o] for a in SC}
    Zs = {a: z(Z[a]) for a in SC}
    # formulas / masses
    fm = {}
    for s_ in L[:5]:
        m = Chem.MolFromSmiles(s_)
        fm[s_] = rmd.CalcMolFormula(m) if m is not None else None
    lf = fm[L[0]]
    tf = q.formula[qk]
    lm_ = fmass(lf) if lf else None
    tm_ = fmass(tf) if tf else None
    # spectra features
    sp = SP[SP.key == qk]
    n_spec = len(sp)
    pols = set(sp.pol)
    ads = list(sp.adduct)
    precs = np.asarray(sp.precursor_mz, float)
    # best (min |ppm|) adduct interpretation per formula
    def ppm(fmass_):
        if fmass_ is None or not n_spec:
            return np.nan
        best = np.inf
        for ad, prec in zip(ads, precs):
            if ad in ADD:
                d = abs((prec + ADD[ad]) - fmass_) / fmass_ * 1e6
                best = min(best, d)
        return best if np.isfinite(best) else np.nan
    lead_ppm, truth_ppm = ppm(lm_), ppm(tm_)
    # any mass-reachable interpretation for the truth within 5 ppm across the common adduct table
    def reachable(fmass_, tol=5.0):
        if fmass_ is None or not n_spec:
            return False
        for ad, prec in zip(ads, precs):
            for d in ADD.values():
                if abs((prec + d) - fmass_) / fmass_ * 1e6 <= tol:
                    return True
        return False
    pool_keys = set(str(k) for k in P[qk]['keys']) if qk in P else set()
    lead_in_pool = keys[0] in pool_keys
    truth_in_pool = qk in pool_keys
    # same-formula challengers + margins
    same = [i for i, s_ in enumerate(L) if i > 0 and fm.get(s_) and fm[s_] == lf] if lf else []
    marg = {a: float(Zs[a][0] - Zs[a][1]) for a in SC}                 # leader vs rank-2
    agree_n = sum(int(np.nanargmax(np.where(np.isfinite(Z[a]), Z[a], -np.inf)) != 0) for a in SC[:4])
    san_agree = int(np.nanargmax(np.where(np.isfinite(Z['san']), Z['san'], -np.inf)) != 0)
    rows.append(dict(
        qk=qk, trank=trank, lib=float(libmax.get(qk, np.nan)), n_spec=n_spec,
        pol='both' if pols == {'positive', 'negative'} else ('pos' if 'positive' in pols else ('neg' if 'negative' in pols else '?')),
        prim_ad=ads[int(np.argmax(np.asarray(sp.n_peaks)))], has_mh=int('[M+H]+' in ads),
        prec=float(np.median(precs)), lead_form=lf, truth_form=tf,
        lead_ppm=lead_ppm, truth_ppm=truth_ppm, lead_reach=reachable(lm_), truth_reach=reachable(tm_),
        lead_in_pool=int(lead_in_pool), truth_in_pool=int(truth_in_pool),
        n_same=len(same), same_best=min(same) if same else -1,
        **{f'm_{a}': marg[a] for a in SC},
        **{f'z1_{a}': float(Zs[a][0]) for a in SC},
        agree_n=agree_n, san_agree=san_agree,
    ))

D = pd.DataFrame(rows)

def bucket(r):
    if r.trank == 1: return 'a_r1'
    if 2 <= r.trank <= 5: return 'b_r2-5'
    if 6 <= r.trank <= 25: return 'c_r6-25'
    if r.lead_form == r.truth_form: return 'd_abs_samef'
    if r.truth_reach: return 'e_abs_reach'
    if not r.truth_in_pool: return 'f_abs_nococo'
    return 'g_abs_other'
D['bucket'] = D.apply(bucket, axis=1)
D['half'] = ['fit' if int(hashlib.md5(k.encode()).hexdigest(), 16) % 2 == 0 else 'test' for k in D.qk]
D['mrr'] = np.where(D.trank >= 1, 1 / D.trank.replace(0, np.nan), 0.0)
D.to_parquet(W / 'r13_feats.parquet')

print('n =', len(D))
print('\n== BUCKET TABLE ==')
bt = D.groupby('bucket').agg(n=('qk', 'size'), mrr_sum=('mrr', 'sum'), lib=('lib', 'median'), n_spec=('n_spec', 'median'))
bt['mrr'] = bt.mrr_sum / bt.n
bt['lost'] = bt.n - bt.mrr_sum
bt['share_of_loss'] = bt.lost / (len(D) - D.mrr.sum())
order = ['a_r1', 'b_r2-5', 'c_r6-25', 'd_abs_samef', 'e_abs_reach', 'f_abs_nococo', 'g_abs_other']
print(bt.reindex([b for b in order if b in bt.index]).drop(columns='mrr_sum').round(3).to_string())
print(f'total MRR {D.mrr.sum()/len(D):.4f}  loss {len(D)-D.mrr.sum():.2f}')

# rank histogram inside b
print('\nrank dist:', D[D.bucket == 'b_r2-5'].trank.value_counts().sort_index().to_dict())

# == AUC per feature, bucket vs rest, with shuffled-label control ==
def auc(x, y):
    x = np.asarray(x, float); y = np.asarray(y, int)
    p, n = x[y == 1], x[y == 0]
    if len(p) == 0 or len(n) == 0: return np.nan
    gt = (p[:, None] > n[None, :]).sum(); eq = (p[:, None] == n[None, :]).sum()
    return (gt + .5 * eq) / (len(p) * len(n))

rng = np.random.default_rng(0)
FEATS = ['lib', 'n_spec', 'has_mh', 'prec', 'lead_ppm', 'truth_ppm', 'lead_in_pool',
         'n_same', 'agree_n', 'san_agree', 'm_v10', 'm_v9', 'm_cp', 'm_v11', 'm_san', 'z1_v10', 'z1_san']
print('\n== AUC (bucket=1 vs rest=0); shuffled p95 in brackets ==')
for b in [x for x in order if x in set(D.bucket)]:
    y = (D.bucket == b).astype(int).values
    if y.sum() < 3:
        print(f'{b}: n={y.sum()} too small for AUC')
        continue
    print(f'-- {b} n={y.sum()} --')
    for f in FEATS:
        x = D[f].values.astype(float)
        ok = np.isfinite(x)
        if ok.sum() < 10 or y[ok].sum() in (0, ok.sum()):
            continue
        a = auc(x[ok], y[ok])
        sh = [auc(rng.permutation(x[ok]), y[ok]) for _ in range(200)]
        p95 = np.nanquantile(sh, .95)
        flag = ' *' if (a - .5) > max(abs(p95 - .5), 0.02) else ''
        print(f'  {f:12s} auc {a:.3f} [shuf p95 {p95:.3f}]{flag}')

# adduct one-hot (categorical) for buckets a vs b
print('\n== adduct x bucket (n) ==')
print(pd.crosstab(D.prim_ad, D.bucket).to_string())
print('\n== pol x bucket ==')
print(pd.crosstab(D.pol, D.bucket).to_string())
