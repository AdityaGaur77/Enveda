# Re-bench SITE on (a) the R7 analog_gen sets and (b) VT-like sets = casmi.derive single-step (VT tier's 46 transforms).
# Adds: random among substructure-related rows, structure-only prior (no query spectrum), sanpier restricted, and per-row dump.
import sys, json, pickle, numpy as np, pandas as pd, pyarrow.parquet as pq, torch
sys.path.insert(0, 'research/r1212'); sys.path.insert(0, 'ext/ahmedberatozer__casmi26-v3-models/code'); sys.path.insert(0, 'ext/sanpier__casmi-spectrum-model-v1')
import site_cell as SC
from casmi import derive as DV
import features as F
from model import SpectrumCandidateModel
from rdkit import Chem, RDLogger; from rdkit.Chem import rdFingerprintGenerator, Descriptors
RDLogger.DisableLog('rdApp.*'); torch.set_grad_enabled(False); torch.set_num_threads(4)
J = json.load(open('research/r1212/siteloc_r7.json')); rows = J['rows']
G = pickle.load(open('research/r1211/r7/gen.pkl', 'rb')); R = pd.DataFrame(G['R']); gen = {(a, b): g for a, b, g in zip(R.A, R.B, R.gen)}
bench = G['bench'].set_index('key')
keys = {r['A'] for r in rows} | {r['B'] for r in rows}
cols = ['inchikey14', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities', 'ionization_mode', 'collision_energy_orig', 'ingest_lib', 'instrument_type'] 
pf = pq.ParquetFile('data/train.parquet'); S = []
for rg in range(pf.metadata.num_row_groups):
    t = pf.read_row_group(rg, columns=cols).to_pandas(); t = t[t.inchikey14.isin(keys)]
    if len(t): S.append(t)
S = pd.concat(S); SH = S[S.adduct == '[M+H]+']
def cons(g):
    prec = float(np.median(g.precursor_mz)); acc = {}
    for mz, it in zip(g.ms2_mzs, g.ms2_normalized_intensities):
        mz = np.asarray(mz, float); it = np.asarray(it, float); ok = (mz < prec - 1.5) & (it > 0)
        if not ok.any(): continue
        mz, it = mz[ok], np.sqrt(it[ok] / it[ok].max())
        for b, v in zip(np.round(mz / 0.01).astype(np.int64), it): acc[b] = acc.get(b, 0.0) + float(v)
    if len(acc) < 3: return None
    b = np.array(sorted(acc)); v = np.array([acc[x] for x in b]); keep = np.sort(np.argsort(-v)[:60]); b, v = b[keep], v[keep]
    return prec, b * 0.01, v / np.linalg.norm(v)
CS = {k: cons(g) for k, g in SH.groupby('inchikey14')}
LIB = {k: list(set(map(str, g.ingest_lib))) for k, g in S.groupby('inchikey14')} if 'ingest_lib' in S else {}
INS = {k: list(set(map(str, g.instrument_type))) for k, g in S.groupby('inchikey14')} if 'instrument_type' in S else {}
def ik(s):
    m = Chem.MolFromSmiles(s)
    try: return Chem.MolToInchiKey(m)[:14] if m is not None else None
    except Exception: return None
# sanpier
cfg = json.load(open('ext/sanpier__casmi-spectrum-model-v1/config.json'))
M = SpectrumCandidateModel(cfg); M.load_state_dict(torch.load('ext/sanpier__casmi-spectrum-model-v1/best_validation_model.pt', map_location='cpu', weights_only=True)['state_dict']); M.eval()
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=cfg['fp_bits']); Q = {}
for k, g in S[S.inchikey14.isin({r['A'] for r in rows})].groupby('inchikey14'):
    rec = []
    for d in g.head(8).itertuples():
        try:
            p, n = F.peaks(d.ms2_mzs, d.ms2_normalized_intensities, d.precursor_mz, cfg['max_peaks']); mm, aa = F.metadata(d.precursor_mz, d.adduct, d.ionization_mode, d.collision_energy_orig); rec.append((p, n, mm, aa))
        except Exception: pass
    tt = [torch.as_tensor(np.array([r[j] for r in rec])) for j in range(4)]
    z, p = M.encode_spectra(tt[0].float(), tt[1].long(), tt[2].float(), tt[3].long()); Q[k] = (z.mean(0), p.mean(0))
def san(k, smis):
    E = np.zeros((len(smis), cfg['fp_bits']), np.float32)
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s)
        if m is not None: Chem.RemoveStereochemistry(m); E[i] = GEN.GetFingerprintAsNumPy(m)
    fp = torch.as_tensor(E); zq, pq_ = Q[k]
    return ((M.encode_molecules(fp) @ zq) / cfg['temperature'] + cfg['fp_score_weight'] * (fp @ pq_) / cfg['fp_bits']).numpy()
def struct_prior(psmi, pcs, cands):
    """same SITE formula with NO query spectrum: sum ib*(1-sh) = prefer sites inside few explained parent fragments"""
    pm, Fr = SC._frags(psmi); out = np.full(len(cands), np.nan)
    expl = []
    for p, ib in zip(pcs[1], pcs[2]):
        fs = [f for f, ms in Fr if np.any(np.abs(ms - p) <= SC.TOL)]
        if fs: expl.append((ib, fs))
    for i, s in enumerate(cands):
        c = Chem.MolFromSmiles(s); st = SC._site(c, pm) if c is not None else None
        if st is None or not expl: continue
        out[i] = sum(ib * (1 - np.mean([bool(st & f) for f in fs])) for ib, fs in expl)
    return out
rng = np.random.default_rng(0); allk = [k for k in CS if CS[k] is not None]
def evaluate(cands, t, A, B):
    psmi = bench.loc[B].smiles
    s = SC.site_scores(psmi, CS[B], CS[A], cands); fin = np.isfinite(s)
    ctrl = [SC.site_scores(psmi, CS[B], (CS[A][0], CS[k][1], CS[k][2]), cands) for k in rng.choice(allk, 5)]
    sp = struct_prior(psmi, CS[B], cands); sn = san(A, cands)
    return dict(n=len(cands), nfin=int(fin.sum()), tfin=bool(fin[t]), site=s.tolist(), ctrl=[c.tolist() for c in ctrl], sp=sp.tolist(), san=sn.tolist(), t=t)
OUT = []
for r in rows:
    A, B = r['A'], r['B']
    if CS.get(A) is None or CS.get(B) is None: continue
    cr7 = gen[(A, B)]; t7 = [i for i, s in enumerate(cr7) if ik(s) == A][0]
    e7 = evaluate(cr7, t7, A, B)
    delta = float(bench.loc[A].mass - bench.loc[B].mass)
    cvt = DV.derive(bench.loc[B].smiles, delta, tol=0.003, max_steps=1, max_per_analog=300)
    kk = {}; [kk.setdefault(ik(s), s) for s in cvt]; kk.pop(None, None); cvt = list(kk.values())
    tv = [i for i, s in enumerate(cvt) if ik(s) == A]
    ev = evaluate(cvt, tv[0], A, B) if tv and len(cvt) >= 2 else None
    OUT.append(dict(A=A, B=B, delta=delta, libA=LIB.get(A), libB=LIB.get(B), insA=INS.get(A), insB=INS.get(B), r7=e7, vt=ev, n_vt=len(cvt), vt_hit=bool(tv)))
pickle.dump(OUT, open(sys.argv[1], 'wb')); print('done', len(OUT))
