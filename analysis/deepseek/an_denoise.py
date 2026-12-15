"""AN_DENOISE kill test: test-like timsTOF spectra hold many tiny peaks (np-examples: median 141 peaks, 61 % below 1 %).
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


ARMS = {'thr005': 0.005, 'thr01': 0.01, 'thr02': 0.02}
res = {a: [] for a in ['raw', *ARMS, *[a + '_ctl' for a in ARMS]]}
meta = []
for k in keys:
    s = t[t.inchikey14 == k]
    smi = s.normalized_smiles.iloc[0]
    m = Chem.MolFromSmiles(smi)
    if m is None:
        continue
    f = rdMolDescriptors.CalcMolFormula(m)
    d = byf.get(f)
    if d is None:
        continue
    d = d[d.key != k]
    if len(d) < 10:
        continue
    cands = [smi] + list(d.smiles.sample(min(100, len(d)), random_state=0))

    def rank(specs):
        y = sc.score_candidates(specs, cands)
        return int((y[1:] > y[0]).sum() + 1)
    rows = list(s.itertuples())
    res['raw'].append(rank([spec(r) for r in rows]))
    for a, thr in ARMS.items():
        sp, ctl, removed = [], [[] for _ in range(5)], 0
        for r in rows:
            it = np.asarray(r.ms2_normalized_intensities, float)
            keep = it >= thr
            if keep.sum() < 3:
                keep = np.argsort(-it)[:3]
                keep = np.isin(np.arange(len(it)), keep)
            nrem = int((~keep).sum()); removed += nrem
            sp.append(spec(r, keep))
            for j in range(5):
                kk = np.ones(len(it), bool)
                if nrem:
                    kk[rng.choice(len(it), nrem, replace=False)] = False
                ctl[j].append(spec(r, kk))
        res[a].append(rank(sp))
        res[a + '_ctl'].append(float(np.mean([rank(c) for c in ctl])))
    meta.append(dict(k=k, np=k in keys_np, n_cands=len(cands), n_spec=len(rows)))
    if len(meta) % 50 == 0:
        print(len(meta), flush=True)

isnp = np.array([x['np'] for x in meta])


def summ(rk, base, sel):
    rk, base = np.asarray(rk, float)[sel], np.asarray(res['raw'], float)[sel]
    rr = np.where(rk <= 25, 1 / rk, 0); rb = np.where(base <= 25, 1 / base, 0)
    dif = rr - rb
    bs = [dif[rng.integers(0, len(dif), len(dif))].mean() for _ in range(2000)]
    return dict(mrr=round(float(rr.mean()), 4), top1=round(float((rk == 1).mean()), 4),
                d_mrr=round(float(dif.mean()), 4), ci=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)])


out = dict(n=len(meta), n_np=int(isnp.sum()), median_cands=int(np.median([x['n_cands'] for x in meta])))
for name, sel in [('all', np.ones(len(meta), bool)), ('np', isnp), ('e180', ~isnp)]:
    if sel.sum() == 0:
        continue
    out[name] = {a: summ(v, None, sel) for a, v in res.items()}
json.dump(out, open('analysis/deepseek/work/an_denoise.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
