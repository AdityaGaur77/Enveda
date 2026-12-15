"""AN_MAXPEAKS test (sibling of an_denoise.py): scorers keep the 96 tallest peaks; test-like spectra median 141.
Does feeding more peaks (128/192/256) at inference help, and does fewer (64) hurt? Same queries/decoys as an_denoise.
Output analysis/deepseek/work/an_maxpeaks.json
Old header: AN_DENOISE kill test: test-like timsTOF spectra hold many tiny peaks (np-examples: median 141 peaks, 61 % below 1 %).
Scorers keep the 96 tallest. Does dropping peaks under a relative threshold before scoring move the truth up among
same-formula decoys?  Scorer: sanpier best_validation_model on keys in sanpier's VALIDATION split (never trained on).
Control: drop the same number of peaks at random (5 draws). Output analysis/deepseek/work/an_denoise.json
usage: python analysis/deepseek/an_denoise.py [n_e180]
"""
import sys, json, numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, 'ext/sanpier__casmi-spectrum-model-v1')
from inference import Scorer
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog('rdApp.*')
TA = ['[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+',
      '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-']
N_E180 = int(sys.argv[1]) if len(sys.argv) > 1 else 300
rng = np.random.default_rng(7)

man = pd.read_parquet('ext/sanpier__casmi-spectrum-model-v1/spectrum_split_manifest.parquet', columns=['key', 'split'])
val = set(man.key[man.split == 'validation']) - set(man.key[man.split == 'train'])
cols = ['ingest_lib', 'inchikey14', 'normalized_smiles', 'adduct', 'ionization_mode', 'precursor_mz',
        'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities']
t = pq.read_table('data/train.parquet', columns=cols,
                  filters=[('ingest_lib', 'in', ['enveda-180', 'enveda-np-examples'])]).to_pandas()
t = t[t.inchikey14.isin(val) & t.adduct.isin(TA)]
keys_np = sorted(set(t.inchikey14[t.ingest_lib == 'enveda-np-examples']))
k180 = sorted(set(t.inchikey14[t.ingest_lib == 'enveda-180']) - set(keys_np))
keys = keys_np + list(rng.choice(k180, min(N_E180, len(k180)), replace=False))
pool = pq.read_table('ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet', columns=['key', 'smiles', 'formula']).to_pandas()
byf = {f: g for f, g in pool.groupby('formula')}
sc = Scorer('ext/sanpier__casmi-spectrum-model-v1', checkpoint='best_validation_model.pt', device='cpu')


def spec(r, keep=None):
    mz, it = np.asarray(r.ms2_mzs, float), np.asarray(r.ms2_normalized_intensities, float)
    if keep is not None:
        mz, it = mz[keep], it[keep]
    ce = r.collision_energy_ev
    return dict(mzs=mz, intensities=it, precursor_mz=r.precursor_mz, adduct=r.adduct, ionization_mode=r.ionization_mode,
                collision_energy=None if ce is None else list(ce))



ARMS = [64, 96, 128, 192, 256]
res = {a: [] for a in ARMS}
meta = []
for k in keys:
    s = t[t.inchikey14 == k]
    smi = s.normalized_smiles.iloc[0]
    m = Chem.MolFromSmiles(smi)
    if m is None:
        continue
    d = byf.get(rdMolDescriptors.CalcMolFormula(m))
    if d is None:
        continue
    d = d[d.key != k]
    if len(d) < 10:
        continue
    cands = [smi] + list(d.smiles.sample(min(100, len(d)), random_state=0))
    rows = list(s.itertuples())
    for a in ARMS:
        sc.cfg['max_peaks'] = a
        y = sc.score_candidates([spec(r) for r in rows], cands)
        res[a].append(int((y[1:] > y[0]).sum() + 1))
    meta.append(dict(k=k, np=k in keys_np, big=bool(max(len(r.ms2_mzs) for r in rows) > 96)))
    if len(meta) % 50 == 0:
        print(len(meta), flush=True)
sc.cfg['max_peaks'] = 96
big = np.array([x['big'] for x in meta]); isnp = np.array([x['np'] for x in meta])


def summ(a, sel):
    rk, base = np.asarray(res[a], float)[sel], np.asarray(res[96], float)[sel]
    rr = np.where(rk <= 25, 1 / rk, 0); rb = np.where(base <= 25, 1 / base, 0); dif = rr - rb
    bs = [dif[rng.integers(0, len(dif), len(dif))].mean() for _ in range(2000)]
    return dict(mrr=round(float(rr.mean()), 4), top1=round(float((rk == 1).mean()), 4), d_mrr=round(float(dif.mean()), 4),
                ci=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)])


out = dict(n=len(meta), n_big=int(big.sum()), n_np=int(isnp.sum()))
for name, sel in [('all', np.ones(len(meta), bool)), ('big', big), ('np', isnp)]:
    if sel.sum():
        out[name] = {str(a): summ(a, sel) for a in ARMS}
json.dump(out, open('analysis/deepseek/work/an_maxpeaks.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
