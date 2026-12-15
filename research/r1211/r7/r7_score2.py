"""R7 step 2: score generated candidates with the LEAK-FREE sanpier model (best_validation_model.pt never saw the
holdout) and price "put the best generated candidate at rank 1 if it beats the current rank 1 by a margin".
Current list per target A = same-formula pool structures ranked by san, top 25. Two regimes: truth PRESENT in the pool
(added if missing) and truth ABSENT (removed). Anchors: TRUE (B's real structure = a confident lib-matched B), PRED
(B's own san rank 1, used only when B's san margin z(r1)-z(r2) >= 1: a 'confident' pipeline answer), CTRL (random
unrelated anchor with an edit path, from r7_gen). Out: research/r1211/r7/score.json"""
import sys, json, pickle, numpy as np, pandas as pd, pyarrow.parquet as pq, torch
sys.path.insert(0, 'ext/sanpier__casmi-spectrum-model-v1'); sys.path.insert(0, 'work/runlogs/p531nl/analog_src')
import features as F
from model import SpectrumCandidateModel
import analog_gen as AG
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog('rdApp.*'); torch.set_grad_enabled(False)
cfg = json.load(open('ext/sanpier__casmi-spectrum-model-v1/config.json'))
M = SpectrumCandidateModel(cfg); M.load_state_dict(torch.load('ext/sanpier__casmi-spectrum-model-v1/best_validation_model.pt', map_location='cpu', weights_only=True)['state_dict']); M.eval()
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=cfg['fp_bits'])
G = pickle.load(open('research/r1211/r7/gen.pkl', 'rb')); R = pd.DataFrame(G['R']); bench = G['bench'].set_index('key')
keys = set(bench.index)
cols = ['inchikey14', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities', 'ionization_mode', 'collision_energy_orig']
pf = pq.ParquetFile('data/train.parquet'); rows = []
for rg in range(pf.metadata.num_row_groups):
    t = pf.read_row_group(rg, columns=cols).to_pandas(); t = t[t.inchikey14.isin(keys)]
    if len(t): rows.append(t)
S = pd.concat(rows).groupby('inchikey14').head(8)
Q = {}
for k, g in S.groupby('inchikey14'):
    recs = []
    for d in g.itertuples():
        try:
            p, n = F.peaks(d.ms2_mzs, d.ms2_normalized_intensities, d.precursor_mz, cfg['max_peaks'])
            mm, aa = F.metadata(d.precursor_mz, d.adduct, d.ionization_mode, d.collision_energy_orig); recs.append((p, n, mm, aa))
        except Exception: pass
    if recs:
        tt = [torch.as_tensor(np.array([r[j] for r in recs])) for j in range(4)]
        z, p = M.encode_spectra(tt[0].float(), tt[1].long(), tt[2].float(), tt[3].long()); Q[k] = (z.mean(0), p.mean(0))
def ik(s):
    m = Chem.MolFromSmiles(s)
    try: return Chem.MolToInchiKey(m)[:14] if m is not None else None
    except Exception: return None
def score(k, smiles):
    zq, pq_ = Q[k]; E = np.zeros((len(smiles), cfg['fp_bits']), np.float32); ok = np.zeros(len(smiles), bool)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        if m is None: continue
        Chem.RemoveStereochemistry(m); E[i] = GEN.GetFingerprintAsNumPy(m); ok[i] = True
    fp = torch.as_tensor(E); v = (M.encode_molecules(fp) @ zq) / cfg['temperature'] + cfg['fp_score_weight'] * (fp @ pq_) / cfg['fp_bits']
    v = v.numpy(); v[~ok] = -1e9; return v
pool = pd.read_parquet('ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet', columns=['key', 'smiles', 'formula'])
pool = pool[pool.formula.isin(set(bench.formula))]
PF = {f: g for f, g in pool.groupby('formula')}
LIST = {}
for k in bench.index:
    if k not in Q: continue
    g = PF.get(bench.formula[k]); ks = list(g.key) if g is not None else []; sm = list(g.smiles) if g is not None else []
    if k not in ks: ks.append(k); sm.append(bench.smiles[k])
    sc = score(k, sm); o = np.argsort(-sc)
    LIST[k] = dict(keys=[ks[i] for i in o], smiles=[sm[i] for i in o], s=sc[o])
def view(k, absent):
    L = LIST[k]; idx = [i for i, x in enumerate(L['keys']) if not (absent and x == k)][:25]
    return [L['keys'][i] for i in idx], [L['smiles'][i] for i in idx], L['s'][idx]
pred = {}
for k, L in LIST.items():
    s = L['s']; zz = (s - s[:25].mean()) / (s[:25].std() + 1e-9)
    if len(s) > 1 and zz[0] - zz[1] >= 1.0: pred[k] = L['smiles'][0]
out = {'targets': 0, 'pred_anchor_n': len(pred), 'pred_anchor_precision': round(np.mean([ik(s) == k for k, s in pred.items()]), 3)}
GE = {}
for A, g in R[R.A.isin(LIST.keys())].groupby('A'):
    true = {}; ctrl = {}; pr = {}
    for r in g.itertuples():
        for s in r.gen: true.setdefault(ik(s), s)
        if r.B in pred:
            ps = pred[r.B]
            if ik(ps) == r.B: [pr.setdefault(ik(s), s) for s in r.gen]
            else:
                d = float(bench.mass[A] - bench.mass[r.B]); gg = set()
                for p in AG.edit_paths(d, 0.003, 2):
                    gg |= AG.generate(ps, p)
                    if len(gg) > 3000: break
                [pr.setdefault(ik(s), s) for s in gg]
    C = R[R.A == A]
    for r in C.itertuples():
        pass
    for d in (true, pr): d.pop(None, None)
    GE[A] = dict(true=true, pred=pr)
# control generation: re-run from the stored control anchors is not stored; regenerate from a random unrelated anchor
rng = np.random.default_rng(11); allk = list(LIST)
for A in GE:
    for _ in range(300):
        C = allk[rng.integers(len(allk))]
        dc = float(bench.mass[A] - bench.mass[C])
        if C != A and abs(dc) > 0.5 and AG.edit_paths(dc, 0.003, 2): break
    gg = set()
    for p in AG.edit_paths(dc, 0.003, 2):
        gg |= AG.generate(bench.smiles[C], p)
        if len(gg) > 3000: break
    GE[A]['ctrl'] = {ik(s): s for s in gg}; GE[A]['ctrl'].pop(None, None)
out['targets'] = len(GE)
for src in ('true', 'pred', 'ctrl'):
    has = [A for A in GE if GE[A][src]]
    out[f'{src}_targets_with_gen'] = len(has); out[f'{src}_recall'] = round(np.mean([A in GE[A][src] for A in has]), 3) if has else 0
    for absent in (False, True):
        for mg in (0.0, 1.0, 2.0):
            for gate in (None, 0.5):
                for slot in (1, 2):
                    g = r = b = f = 0
                    for A in has:
                        ks, sm, s = view(A, absent)
                        gk = [x for x in GE[A][src] if x not in ks]
                        if not gk: continue
                        gs = score(A, [GE[A][src][x] for x in gk]); j = int(np.argmax(gs))
                        allv = np.concatenate([s, gs]); sd = allv.std() + 1e-9
                        if len(s) and (gs[j] - s[0]) / sd < mg: continue
                        if gate is not None and len(s) > 1 and (s[0] - s[1]) / sd >= gate: continue
                        f += 1; t = ks.index(A) + 1 if A in ks else 0
                        if gk[j] == A: new = slot if len(ks) >= slot - 1 else 1
                        else: new = t + 1 if (t >= slot and t < 25) else (0 if t == 25 else t)
                        d = (1 / new if new else 0) - (1 / t if t else 0); g += d; r += d > 0; b += d < 0
                    out[f'{src}_{"absent" if absent else "present"}_m{mg}_g{gate}_s{slot}'] = dict(fires=f, resc=r, brk=b, gain=round(g, 2))
json.dump(out, open('research/r1211/r7/score2.json', 'w'), indent=1); print('ok')
pickle.dump(dict(GE=GE, LIST={k: dict(keys=v['keys'][:25], s=v['s'][:25]) for k, v in LIST.items()}, pred=pred), open('research/r1211/r7/score_cache.pkl', 'wb'))
