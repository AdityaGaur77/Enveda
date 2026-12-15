import numpy as np, pandas as pd, importlib.util, os, sys, types, time, json
ROOT = r'C:/Users/adity/Downloads/Enveda'
SAN = f'{ROOT}/ext/sanpier__casmi-spectrum-model-v1'
POOL = f'{ROOT}/ext/ahmedberatozer__casmi26-v2-pool'

M = pd.read_parquet(f'{ROOT}/work/hardbench/bench_hard_mols.parquet')
np_ = M[M.stratum == 'np']
S = pd.read_parquet(f'{ROOT}/work/hardbench/bench_hard_spectra.parquet')
Sn = S[S.mid.isin(set(np_.mid))]
print('np mols', len(np_), 'np spectra', len(Sn))
print('ingest_lib in np spectra', Sn.ingest_lib.value_counts().to_dict())
print('adduct', Sn.adduct.value_counts().to_dict())
print('cols', list(Sn.columns))
print('spec per mol', Sn.groupby('mid').size().describe().to_dict())

pk = types.ModuleType('_pr'); pk.__path__ = [SAN]; sys.modules['_pr'] = pk
for n in ('features', 'model'):
    sp = importlib.util.spec_from_file_location('_pr.' + n, os.path.join(SAN, n + '.py'))
    m = importlib.util.module_from_spec(sp); sys.modules[sp.name] = m; sp.loader.exec_module(m)
feat = sys.modules['_pr.features']
cfg = json.load(open(f'{SAN}/config.json'))
print('cfg', {k: cfg[k] for k in ('max_peaks', 'min_peaks', 'fp_bits', 'temperature', 'fp_score_weight') if k in cfg})
P = pd.read_parquet(f'{POOL}/pool_meta.parquet', columns=['smiles'])
t0 = time.time(); n = 0
for i in range(2000):
    try:
        feat.structure(P.smiles.values[i], 2048); n += 1
    except Exception:
        pass
dt = time.time() - t0
print(f'structure: {n} in {dt:.1f}s -> {dt / n * 1000:.2f} ms/mol, 149k at 14 procs ~ {149000 * dt / n / 14 / 60:.1f} min')

import torch
net = sys.modules['_pr.model'].SpectrumCandidateModel(cfg)
net.load_state_dict(torch.load(f'{SAN}/best_validation_model.pt', map_location='cpu', weights_only=True)['state_dict'])
net.eval(); torch.set_num_threads(12)
# time spectra encode batch of 48, and molecules encode batch of 700
r = Sn[Sn.mid == np_.mid.iloc[0]]
pk_list, ns = [], []
for x in r.itertuples():
    p, nn_ = feat.peaks(x.mz, x.it, x.prec, cfg['max_peaks'])
    mt, ad = feat.metadata(x.prec, x.adduct, x.mode, x.ce_ev)
    pk_list.append(p); ns.append(nn_)
    if len(pk_list) >= 48: break
    md = [mt]; ads = [ad]
md, ads = [], []
for x in r.itertuples():
    mt, ad = feat.metadata(x.prec, x.adduct, x.mode, x.ce_ev)
    md.append(mt); ads.append(ad)
    if len(md) >= len(pk_list): break
with torch.inference_mode():
    t0 = time.time()
    for _ in range(10):
        Z, Pp = net.encode_spectra(torch.tensor(np.stack(pk_list)), torch.tensor(ns), torch.tensor(np.stack(md)), torch.tensor(ads))
    print('encode_spectra batch48 x10', f'{time.time() - t0:.2f}s')
    F = torch.zeros(len(pk_list) and 700, 2048)
    F = torch.tensor(np.random.randint(0, 2, (700, 2048)).astype(np.float32))
    t0 = time.time()
    for _ in range(10):
        Mz = net.encode_molecules(F)
    print('encode_molecules 700 x10', f'{time.time() - t0:.2f}s')
