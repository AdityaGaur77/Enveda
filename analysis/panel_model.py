"""Panel study: how does FPNet A (never trained on enveda-np-examples) fail on unseen molecules?

For each np-examples structure: z from its spectra (engine recipe: mean of per-spectrum and per-polarity merged
logits), candidates = pool structures within +-10 ppm of the measured neutral mass, score f.z.
Writes per-molecule rows to work/panel/panel_fpnet.parquet and prints error analysis and prior sweeps.
"""
import os
import sys
import time

import numpy as np
import pandas as pd

CODE = r'C:/Users/adity/Downloads/Enveda/ext/ahmedberatozer__casmi26-v4b-models/code'
sys.path.insert(0, CODE)
import torch  # noqa: E402
from casmi import fpnet, fpnet6, chem  # noqa: E402
from casmi.spectra import merge_spectra  # noqa: E402

torch.set_num_threads(8)
W = r'C:/Users/adity/Downloads/Enveda/work/cache'
POOL = r'C:/Users/adity/Downloads/Enveda/ext/ahmedberatozer__casmi26-v2-pool'
POP = r'C:/Users/adity/Downloads/Enveda/ext/dmitriigluzdov__casmi26-pubchem-popularity-prior'
OUT = r'C:/Users/adity/Downloads/Enveda/work/panel'
os.makedirs(OUT, exist_ok=True)
NP_LIB = 9

t0 = time.time()
MODEL = sys.argv[1]; TAG = sys.argv[2]
bank = fpnet6.ModelBank([MODEL], device='cpu')
meta = pd.read_parquet(f'{W}/spec_meta.parquet')
off = np.load(f'{W}/spec_off.npy'); smz = np.load(f'{W}/spec_mz.npy'); sit = np.load(f'{W}/spec_it.npy')
st = pd.read_parquet(f'{W}/train_structs.parquet', columns=['sid', 'key', 'mass', 'smiles', 'formula'])
pool = pd.read_parquet(f'{POOL}/pool_meta.parquet', columns=['key', 'mass', 'formula', 'src', 'train_sid', 'smiles'])
pmass = pool.mass.values
pfp = np.load(f'{POOL}/pool_fp.npy', mmap_mode='r')
nbits = len(np.load(f'{POOL}/fp_bits.npy'))
pop = np.load(f'{POP}/pool_lsid.npy').astype(np.float64) + np.load(f'{POP}/pool_lpmid.npy').astype(np.float64)
npb = np.load(f'{POP}/pool_np.npy').astype(np.int64)
key2pid = dict(zip(pool.key.values, np.arange(len(pool))))
print(f'loaded {time.time() - t0:.0f}s', flush=True)

ce = meta.ce_mean.values
rows = []
q = meta.index[meta.lib.values == NP_LIB].values
for sid, grp in meta.loc[q].groupby('sid'):
    spectra = []
    for i in grp.index.values:
        a, b = off[i], off[i + 1]
        spectra.append(dict(mz=smz[a:b].astype(np.float64), it=sit[a:b].astype(np.float64),
                            mode=int(meta['mode'].values[i]), adduct=meta.adduct.values[i],
                            prec=float(meta.precursor_mz.values[i]), ce=float(ce[i]) if np.isfinite(ce[i]) else np.nan,
                            ce_n=int(meta.ce_n.values[i]) if meta.ce_n.values[i] > 0 else 1))
    items_s = []
    for s in spectra:
        pm, pi = fpnet.prep_peaks(s['mz'], s['it'], s['prec'])
        ok = np.isfinite(s['ce'])
        items_s.append(dict(mz=pm, it=pi, prec=s['prec'], adduct_ix=chem.adduct_index(s['adduct']),
                            ce=s['ce'] if ok else 0.0, ce_known=1.0 if ok else 0.0, n_merged=min(s['ce_n'], 8),
                            mode=float(s['mode'])))
    items_m = []
    for md in (1, -1):
        g = [s for s in spectra if s['mode'] == md]
        if not g:
            continue
        mm, ii = merge_spectra([(s['mz'], s['it']) for s in g])
        prec = float(np.median([s['prec'] for s in g]))
        pm, pi = fpnet.prep_peaks(mm, ii, prec)
        ces = [s['ce'] for s in g if np.isfinite(s['ce'])]
        ads = [s['adduct'] for s in g]
        items_m.append(dict(mz=pm, it=pi, prec=prec, adduct_ix=chem.adduct_index(max(set(ads), key=ads.count)),
                            ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0,
                            n_merged=min(sum(s['ce_n'] for s in g), 8), mode=float(md)))
    zs, _ = bank.logits_el(items_s)
    zm, _ = bank.logits_el(items_m)
    z = 0.5 * (zs.mean(0) + zm.mean(0))
    target = float(np.nanmedian(meta.nm.values[grp.index.values]))
    tol = target * 10e-6
    a = np.searchsorted(pmass, target - tol, 'left'); b = np.searchsorted(pmass, target + tol, 'right')
    cand = np.arange(a, b)
    tkey = st.key.values[sid]
    tpid = key2pid.get(tkey, -1)
    if tpid < 0 or not (a <= tpid < b):
        rows.append(dict(sid=int(sid), n_cand=len(cand), truth_in=False))
        continue
    F = np.unpackbits(np.asarray(pfp[a:b]), axis=1)[:, :nbits].astype(np.float32)
    fz = F @ z
    ti = tpid - a
    order = np.argsort(-fz, kind='stable')
    rank = int(np.where(order == ti)[0][0]) + 1
    top = order[0]
    inter = float(F[top] @ F[ti]); tan = inter / (F[top].sum() + F[ti].sum() - inter + 1e-9)
    rows.append(dict(sid=int(sid), n_cand=len(cand), truth_in=True, rank=rank, fz_gap=float(fz[order[0]] - fz[ti]),
                     top_same_formula=bool(pool.formula.values[a + top] == pool.formula.values[tpid]),
                     top_tanimoto=tan, n_same_formula=int((pool.formula.values[a:b] == pool.formula.values[tpid]).sum()),
                     truth_pop=float(pop[tpid]), top_pop=float(pop[a + top]),
                     truth_np=int(npb[tpid]), cand_a=int(a), cand_b=int(b), truth_pid=int(tpid)))
    np.save(f'{OUT}/fz_{TAG}_{sid}.npy', fz.astype(np.float32))
    if len(rows) % 50 == 0:
        print(len(rows), f'{time.time() - t0:.0f}s', flush=True)

df = pd.DataFrame(rows)
df.to_parquet(f'{OUT}/panel_{TAG}.parquet', index=False)
d = df[df.truth_in]
rr = np.where(d['rank'] <= 25, 1.0 / d['rank'], 0.0)
print(f'molecules {len(df)}, truth in window {len(d)}; model {TAG} alone: top1 {(d["rank"] == 1).mean():.3f} MRR@25 {rr.mean():.3f}')
e = d[d['rank'] > 1]
print(f'errors {len(e)}: top-1 has same formula {e.top_same_formula.mean():.3f}; top-1 Tanimoto to truth median '
      f'{e.top_tanimoto.median():.3f}, share >0.7 {(e.top_tanimoto > 0.7).mean():.3f}; truth pop > top pop {(e.truth_pop > e.top_pop).mean():.3f}')
print(f'time {time.time() - t0:.0f}s')
