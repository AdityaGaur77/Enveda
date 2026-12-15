"""Wide-pool MS2 gate: can the frozen forward-fragmentation scorer rank the truth inside the 55.9 M
same-formula PubChem set?

For each stand-in molecule we know the truth (visible_test_truth.parquet -> train row -> SMILES) and its exact
formula. The wide pool contains every truth (400/400). If frag_rescore puts the truth near the top of the
same-formula set, a formula-restricted wide tier is a real rank-1 lever for the class-3 half of the test. If it
buries the truth at rank ~500, the wide pool is unusable without a much better scorer and the whole channel dies.

Usage: python wide_ms2_gate.py [n_molecules] [ppm]
"""
import io
import json
import os
import sys
import time

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, r'C:\Users\adity\AppData\Local\Temp\opencode\kout\formula')

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog('rdApp.*')
import frag_rescore as frag

N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
PPM = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
T0 = time.time()

DATA = r'C:\Users\adity\Downloads\Enveda\data'
POOL = r'C:\Users\adity\AppData\Local\Temp\opencode\np2\pool.parquet'
TRUTH = r'C:\Users\adity\Downloads\Enveda\work\validation_intel\visible_test_truth.parquet'

# ---- truth -------------------------------------------------------------------------------------------
tr_meta = pd.read_parquet(os.path.join(DATA, 'train.parquet'),
                          columns=['inchikey14', 'normalized_smiles', 'ingest_lib'])
t = pd.read_parquet(TRUTH)
t['ik'] = t['inchikey14'].astype(str).str[:14]
g = t.groupby('molecule_id', sort=True)['ik'].agg(lambda s: sorted(set(s)))
g = g[g.map(len) == 1]                       # unambiguous truth only
ids = list(g.index)[:N]
truth = {m: g[m][0] for m in ids}
rows = t.drop_duplicates('molecule_id').set_index('molecule_id')['row'].to_dict()

# sanity: the recorded `row` really points at the same structure in train.parquet
chk = 0
for m in ids[:20]:
    chk += int(str(tr_meta.iloc[int(rows[m])].inchikey14)[:14] == truth[m])
print(f'truth row map verified {chk}/20', flush=True)
smi_of = {}
for m in ids:
    smi_of[m] = str(tr_meta.iloc[int(rows[m])].normalized_smiles)
print('row-1 smiles:', smi_of[ids[0]][:80], flush=True)


def formula(smi):
    mol = Chem.MolFromSmiles(smi)
    return rdMolDescriptors.CalcMolFormula(mol) if mol is not None else None


def mass(smi):
    mol = Chem.MolFromSmiles(smi)
    return rdMolDescriptors.CalcExactMolWt(mol) if mol is not None else None


F = {m: formula(smi_of[m]) for m in ids}
M = {m: mass(smi_of[m]) for m in ids}
missing = [m for m in ids if not F[m] or not M[m]]
print('unparsed truths:', missing, flush=True)

# ---- wide pool slice ---------------------------------------------------------------------------------
ms = np.array([M[m] for m in ids if M[m]])
lo, hi = float(ms.min()) * (1 - (PPM + 20) * 1e-6), float(ms.max()) * (1 + (PPM + 20) * 1e-6)
forms = {F[m] for m in ids if F[m]}
t1 = time.time()
dset = ds.dataset(POOL, format='parquet')
tab = dset.to_table(columns=['ik14', 'smiles', 'formula', 'mass', 'in_pubchem', 'in_np'],
                    filter=(ds.field('formula').isin(sorted(forms)))
                    & (ds.field('mass') >= lo) & (ds.field('mass') <= hi))
d = tab.to_pandas().reset_index(drop=True)
d['ik14'] = d['ik14'].astype(str).str[:14]
d['in_pubchem'] = (d['in_pubchem'] == True).astype(np.int8)
d['in_np'] = (d['in_np'] == True).astype(np.int8)
print(f'pool slice {len(d):,} rows / {d.formula.nunique()} formulas in {time.time() - t1:.1f}s'
      f' | in_pubchem {int(d.in_pubchem.sum()):,}', flush=True)

# ---- spectra -----------------------------------------------------------------------------------------
te = pd.read_parquet(os.path.join(DATA, 'test.parquet'),
                     columns=['molecule_id', 'ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz',
                              'adduct', 'ionization_mode'])
te['molecule_id'] = te.molecule_id.astype(str)
te = te[te.molecule_id.isin(set(ids))]
spec = {}
for m, gg in te.groupby('molecule_id', sort=False):
    out = []
    for r in gg.itertuples():
        mz = np.asarray(r.ms2_mzs, float).ravel()
        it = np.asarray(r.ms2_normalized_intensities, float).ravel()
        n = min(len(mz), len(it))
        if n and float(r.precursor_mz) > 0:
            out.append(dict(mz=mz[:n], it=it[:n], prec=float(r.precursor_mz), adduct=str(r.adduct),
                            mode=1 if str(r.ionization_mode).lower().startswith('pos') else -1))
    spec[m] = out
print(f'{len(spec)} molecules, {sum(len(v) for v in spec.values())} spectra', flush=True)

frag.warmup()
cache = {}
res = []
for k, m in enumerate(ids):
    if not F[m]:
        continue
    f, mm = F[m], M[m]
    c = d[(d.formula == f) & ((d.mass - mm).abs() <= mm * PPM * 1e-6)]
    c = c.drop_duplicates('ik14')
    cands = c.smiles.astype(str).tolist()
    iks = c.ik14.tolist()
    if truth[m] not in set(iks):
        res.append(dict(mid=m, n=len(cands), rank=None, status='truth_absent'))
        continue
    t2 = time.time()
    sc = frag.score_molecule(spec[m], cands, cache=cache)
    s = np.array([-np.inf if x is None else float(x) for x in sc])
    order = np.argsort(-s, kind='stable')
    rk = int(np.where(np.array(iks)[order] == truth[m])[0][0]) + 1
    # rank inside several sub-universes: the 710k "documented" pool, the natural-product flag, and their union
    subs = {}
    ip = c.in_pubchem.values
    npf = c.in_np.values
    for tag, mask in (('pool', ip == 1), ('novel', ip == 0), ('np', npf == 1),
                      ('np_novel', (npf == 1) & (ip == 0)), ('pool_np', (npf == 1) & (ip == 1))):
        idx = [i for i in order if mask[i]]
        ii = [iks[i] for i in idx]
        subs[tag] = dict(n=len(idx), rank=(ii.index(truth[m]) + 1) if truth[m] in ii else None)
    rkn = subs['novel']['rank']
    top = [(round(float(s[i]), 4), bool(ip[i]), bool(npf[i])) for i in order[:3]]
    res.append(dict(mid=m, n=len(cands), n_novel=int((ip == 0).sum()), n_np=int(npf.sum()), rank=rk,
                    rank_novel=rkn, subs=subs, truth_in_np=bool(npf[iks.index(truth[m])]),
                    truth_in_pool=bool(ip[iks.index(truth[m])]),
                    score_truth=round(float(s[order[rk - 1]]), 4),
                    score_best=top[0][0], top=top, secs=round(time.time() - t2, 1), status='ok'))
    if (k + 1) % 10 == 0:
        done = [r for r in res if r['status'] == 'ok']
        print(f'  {k + 1}/{len(ids)} elapsed {time.time() - T0:.0f}s | top1 '
              f'{sum(1 for r in done if r["rank"] == 1)}/{len(done)} | top25 '
              f'{sum(1 for r in done if r["rank"] <= 25)}/{len(done)}', flush=True)

ok = [r for r in res if r['status'] == 'ok']
print(f'\n=== n={len(ok)} fragments scored, wall {time.time() - T0:.0f}s')
if ok:
    rk = np.array([r['rank'] for r in ok])
    ns = np.array([r['n'] for r in ok])
    print(f'candidates per molecule: median {int(np.median(ns))} max {int(ns.max())}')
    for kk in (1, 3, 5, 10, 25, 50, 100, 250):
        print(f'  truth within top {kk:>3}: {int((rk <= kk).sum()):3}/{len(ok)} = {(rk <= kk).mean():.3f}')
    print(f'  rank percentiles: ' + json.dumps({str(q): int(np.percentile(rk, q)) for q in (10, 25, 50, 75, 90)}))
    rn = [r for r in ok if r['rank_novel'] is not None]
    if rn:
        rkn = np.array([r['rank_novel'] for r in rn])
        print(f'  novel-only rank (n={len(rn)}): top1 {int((rkn == 1).sum())} top25 {int((rkn <= 25).sum())} '
              f'median {int(np.median(rkn))}')
    for tag in ('pool', 'novel', 'np', 'np_novel', 'pool_np'):
        sub = [(r['subs'][tag]['rank'], r['subs'][tag]['n']) for r in ok if r['subs'][tag]['rank'] is not None]
        if not sub:
            print(f'  [{tag:9}] truth never present'); continue
        rr = np.array([x[0] for x in sub]); nn = np.array([x[1] for x in sub])
        print(f'  [{tag:9}] present {len(sub):3}/{len(ok)} | median set {int(np.median(nn)):5} | '
              f'top1 {int((rr == 1).sum()):3} top5 {int((rr <= 5).sum()):3} top25 {int((rr <= 25).sum()):3} '
              f'| median rank {int(np.median(rr))}')
    print(f'  truth in the 710k pool: {sum(r["truth_in_pool"] for r in ok)}/{len(ok)} | '
          f'in_np: {sum(r["truth_in_np"] for r in ok)}/{len(ok)}')
    print(f'  mean best score {np.mean([r["score_best"] for r in ok]):.3f} | mean truth score '
          f'{np.mean([r["score_truth"] for r in ok]):.3f}')
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'wide_ms2_gate.json'), 'w'),
          indent=1, default=str)
print('wrote wide_ms2_gate.json')
