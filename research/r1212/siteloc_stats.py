"""Stats + sanpier baseline for SITE (siteloc_r7.json). sanpier best_validation (leak-free on this sanpier-holdout bench)
scores every generated candidate with A's [M+H]+ train spectra. Bootstrap CI over targets, md5 halves.
Out: research/r1212/siteloc_stats.json"""
import json, hashlib, sys, numpy as np, pandas as pd, pyarrow.parquet as pq, torch, pickle
sys.path.insert(0, 'ext/sanpier__casmi-spectrum-model-v1')
import features as F
from model import SpectrumCandidateModel
from rdkit import Chem, RDLogger; from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog('rdApp.*'); torch.set_grad_enabled(False); torch.set_num_threads(2)
J = json.load(open('research/r1212/siteloc_r7.json')); rows = J['rows']
G = pickle.load(open('research/r1211/r7/gen.pkl', 'rb')); R = pd.DataFrame(G['R']); gen = {(a, b): g for a, b, g in zip(R.A, R.B, R.gen)}
cfg = json.load(open('ext/sanpier__casmi-spectrum-model-v1/config.json'))
M = SpectrumCandidateModel(cfg); M.load_state_dict(torch.load('ext/sanpier__casmi-spectrum-model-v1/best_validation_model.pt', map_location='cpu', weights_only=True)['state_dict']); M.eval()
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=cfg['fp_bits'])
A = {r['A'] for r in rows}
cols = ['inchikey14', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities', 'ionization_mode', 'collision_energy_orig']
pf = pq.ParquetFile('data/train.parquet'); S = []
for rg in range(pf.metadata.num_row_groups):
    t = pf.read_row_group(rg, columns=cols).to_pandas(); t = t[t.inchikey14.isin(A)]
    if len(t): S.append(t)
S = pd.concat(S).groupby('inchikey14').head(8); Q = {}
for k, g in S.groupby('inchikey14'):
    rec = []
    for d in g.itertuples():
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
def top1(sc, t):
    sc = np.nan_to_num(np.asarray(sc, float), nan=-1e9); w = np.flatnonzero(sc == sc.max()); return (t in w) / len(w)
zz = lambda v: (np.asarray(v, float) - np.nanmean(v)) / (np.nanstd(v) + 1e-9)
T = []
for r in rows:
    s = san(r['A'], gen[(r['A'], r['B'])]); site = np.nan_to_num(np.asarray(r['site'], float), nan=np.nanmin(r['site']))
    T.append(dict(h=int(hashlib.md5(r['A'].encode()).hexdigest(), 16) % 2, rnd=1 / r['n'], site=top1(site, r['t']), ctrl=np.mean([top1(c, r['t']) for c in r['ctrl']]),
                  san=top1(s, r['t']), both=top1(zz(s) + zz(site), r['t']), both2=top1(zz(s) + 2 * zz(site), r['t'])))
D = pd.DataFrame(T); rng = np.random.default_rng(0)
out = {'n': len(D)}
for c in ('rnd', 'ctrl', 'san', 'site', 'both', 'both2'):
    bs = [D[c].values[rng.integers(0, len(D), len(D))].sum() for _ in range(2000)]
    out[c] = dict(sum=round(D[c].sum(), 2), ci=[round(float(np.quantile(bs, .025)), 1), round(float(np.quantile(bs, .975)), 1)],
                  half0=round(D[D.h == 0][c].sum(), 2), half1=round(D[D.h == 1][c].sum(), 2))
d = (D.site - D.ctrl).values; bs = [d[rng.integers(0, len(d), len(d))].sum() for _ in range(2000)]
out['site_minus_ctrl_ci'] = [round(float(np.quantile(bs, .025)), 1), round(float(np.quantile(bs, .975)), 1)]
d = (D.both - D.san).values; bs = [d[rng.integers(0, len(d), len(d))].sum() for _ in range(2000)]
out['both_minus_san_ci'] = [round(float(np.quantile(bs, .025)), 1), round(float(np.quantile(bs, .975)), 1)]
json.dump(out, open('research/r1212/siteloc_stats.json', 'w'), indent=1); print(json.dumps(out, indent=1))
