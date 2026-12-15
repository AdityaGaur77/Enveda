"""Sanpier as a cheap prefilter on R8_TIMS capped-2000 pools: truth rank by sanpier, pop, z-sum. Writes work/r9_san_tims.csv"""
import json, sys, numpy as np, pandas as pd, torch
from pathlib import Path
R = Path('C:/Users/adity/Downloads/Enveda'); SAN = R / 'ext/sanpier__casmi-spectrum-model-v1'; W = R / 'analysis/deepseek/work'
sys.path.insert(0, str(SAN))
import features as sanf
from model import SpectrumCandidateModel
from rdkit import Chem, RDLogger; from rdkit.Chem import rdFingerprintGenerator; RDLogger.DisableLog('rdApp.*')
torch.set_num_threads(4)
cfg = json.loads((SAN / 'config.json').read_text()); m = SpectrumCandidateModel(cfg)
m.load_state_dict(torch.load(SAN / 'best_validation_model.pt', map_location='cpu', weights_only=True)['state_dict']); m.eval()
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
d = pd.read_parquet(W / 'r5_pool_cands_tims.parquet'); sp = pd.read_parquet(W / 'r8_tims_spectra.parquet')
def z(v): v = np.asarray(v, float); return (v - v.mean()) / (v.std() + 1e-12)
out = []
for qk, g in d.groupby('qk'):
    g = g.reset_index(drop=True)
    if qk not in set(g.ck): continue
    t = int(np.flatnonzero(g.ck.values == qk)[0])
    recs = []
    for r in sp[sp.key == qk].itertuples():
        p, nn = sanf.peaks(np.asarray(r.mzs), np.asarray(r.its), float(r.precursor_mz), cfg['max_peaks'])
        mm, aa = sanf.metadata(float(r.precursor_mz), r.adduct, r.pol, r.collision_energy_ev)
        recs.append((p, nn, mm, aa))
    with torch.inference_mode():
        tt = [torch.as_tensor(np.array([x[j] for x in recs])) for j in range(4)]
        zz, pp = m.encode_spectra(tt[0].float(), tt[1].long(), tt[2].float(), tt[3].long()); zq = zz.mean(0); pq = pp.mean(0)
        E = np.zeros((len(g), cfg['fp_bits']), np.float32)
        for i, s in enumerate(g.smiles):
            mol = Chem.MolFromSmiles(s)
            if mol is not None:
                Chem.RemoveStereochemistry(mol); E[i] = gen.GetFingerprintAsNumPy(mol)
        fp = torch.as_tensor(E)
        san = ((m.encode_molecules(fp) @ zq) / cfg['temperature'] + cfg['fp_score_weight'] * (fp @ pq) / cfg['fp_bits']).numpy()
    pop = g['pop'].fillna(g['pop'].min()).values
    rk = lambda v: 1 + (v > v[t]).sum()
    out.append(dict(qk=qk, n=len(g), san=rk(san), pop=rk(pop), sp=rk(z(san) + 0.5 * z(pop))))
r = pd.DataFrame(out); r.to_csv(W / 'r9_san_tims.csv', index=False)
for a in ['san', 'pop', 'sp']:
    print(a, 'median', r[a].median(), ' '.join(f'top{k}:{(r[a]<=k).mean():.2f}' for k in (25, 100, 300, 600, 1000)))
