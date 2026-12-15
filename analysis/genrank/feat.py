"""genrank step 2: score generated products with the bench feature code and build merged candidate tables.

For every np molecule: products from gen.py that are NOT already in the pool window (plus the truth product, which is
'in the pool' only before removal) get
  neural  sanpier best_validation + control model, per spectrum (rrk_lib.neural_per_spectrum = build_bench math)
  RR8     49 vendor features + frag_def / frag_base per spectrum (rrk_lib.rr8_per_spectrum = build_bench _rr_job)
Pre-gate: per molecule at most NPRE products, best 0.5 z(nn) + 0.5 z(nn_ctrl) first (z vs the pool list stats).
Pool rivals: the bench 60-cap lists (bench_hard.parquet / bench_hard_spec.parquet), unchanged.
Both are aggregated with one function (mean / max / min over spectra, nn smax, pos / neg means) -> work/genrank/
cands.parquet: one row per (mid, candidate) with origin 'pool' / 'gen', metric key, is_truth, and analog features vs
the spectrum-retrieved parents (Tanimoto to each of the top-20 parents and that parent's modcos).

fiora_venv python -I -X utf8 analysis/genrank/feat.py [--procs 14] [--npre 60]
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = 'C:/Users/adity/Downloads/Enveda'
OUT = f'{ROOT}/work/genrank'
HB = f'{ROOT}/work/hardbench'
SAN = f'{ROOT}/ext/sanpier__casmi-spectrum-model-v1'
CTRL = f'{ROOT}/work/synth_results/A/out_scontrol'
VENDOR = f'{ROOT}/analysis/hardbench/vendor'
sys.path.insert(0, f'{ROOT}/analysis/rrk'); sys.path.insert(0, f'{ROOT}/analysis/hardbench'); sys.path.insert(0, VENDOR)
KP = 20
FP_TAUT_MAX = 200
_W = {}


def spectra_of(g):
    return [dict(spec=int(r.spec), mz=np.asarray(r.mz, float), it=np.asarray(r.it, float), prec=float(r.prec),
                 adduct=str(r.adduct), mode=str(r.mode).lower(), ce_ev=np.asarray(r.ce_ev if r.ce_ev is not None else [], float))
            for r in g.itertuples()]


def _init_rr():
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    os.environ.setdefault('NUMBA_CACHE_DIR', f'{OUT}/numba')
    import frag_rescore as frag
    import rr_features as rf
    import rrk_lib
    frag.warmup()
    _W.update(frag=frag, rf=rf, L=rrk_lib)


def _rr_job(j):
    mid, pids, smis, spectra = j
    try:
        rr = _W['L'].rr8_per_spectrum(_W['rf'], _W['frag'], spectra, smis, {}, {})   # [n_spec, n_cand, n_names]
        return mid, pids, [s['spec'] for s in spectra], rr, None
    except Exception as exc:
        return mid, pids, [], None, f'{mid}: {exc}'


def _fp_job(smi):
    """sanpier features.structure() fingerprint, but with a bounded tautomer enumerator (FP_TAUT_MAX transforms;
    identical whenever enumeration finishes below the bound, which is almost always)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    try:
        mol = Chem.MolFromSmiles(smi)
        Chem.RemoveStereochemistry(mol)
        te = rdMolStandardize.TautomerEnumerator(); te.SetMaxTautomers(FP_TAUT_MAX); te.SetMaxTransforms(FP_TAUT_MAX)
        mol = te.Canonicalize(mol)
        return smi, rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprintAsNumPy(mol).astype(np.float32)
    except Exception:
        return smi, None


def neural_models():
    import torch
    import build_bench as bb
    mods = bb.san_mod()
    out = {}
    for tag, d, cfgf in (('nn', SAN, 'config.json'), ('nn_ctrl', CTRL, 'config_used.json')):
        cfg = json.load(open(f'{d}/{cfgf}'))
        net = mods['model'].SpectrumCandidateModel(cfg)
        net.load_state_dict(torch.load(f'{d}/best_validation_model.pt', map_location='cpu', weights_only=True)['state_dict'])
        net.eval(); out[tag] = (net, cfg)
    torch.set_num_threads(14)
    return mods['features'], out, torch


def aggregate_long(T, rf):
    """T: long table (mid, pid, spec, mode, RR8 names, nn cols) -> per-candidate raw features (train_rank style)."""
    import rrk_lib as L
    names, spec = L.rr_names(rf)
    g = T.groupby(['mid', 'pid'], sort=False)
    parts = [g[spec].mean().add_suffix('_mean'), g[spec].max().add_suffix('_max'), g[spec].min().add_suffix('_min'),
             g[list(L.NN_COLS)].mean(), g[list(L.NN_COLS)].max().add_suffix('_smax'), g[list(rf.CAND_FEATURES)].first()]
    for tag, flag in (('pos', 'positive'), ('neg', 'negative')):
        parts.append(T[T['mode'] == flag].groupby(['mid', 'pid'], sort=False)[list(L.POSNEG_COLS)].mean().add_suffix('_' + tag))
    return pd.concat(parts, axis=1).reset_index()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--procs', type=int, default=14); ap.add_argument('--npre', type=int, default=60)
    ap.add_argument('--n', type=int, default=0); ap.add_argument('--tag', default='')
    ap.add_argument('--parents', default=f'{OUT}/parents_k20.parquet')
    a = ap.parse_args()
    import rr_features as rf
    import rrk_lib as L
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.Descriptors import ExactMolWt
    RDLogger.DisableLog('rdApp.*')
    t0 = time.time()
    M = pd.read_parquet(f'{HB}/bench_hard_mols.parquet'); M = M[M.stratum == 'np'].set_index('mid')
    C = pd.read_parquet(f'{HB}/bench_hard.parquet'); C = C[C.stratum == 'np']
    S = pd.read_parquet(f'{HB}/bench_hard_spectra.parquet'); S = S[S.mid.isin(M.index)]
    PR = pd.read_parquet(f'{OUT}/products{a.tag}.parquet')
    if a.n:
        keep = set(pd.Series(sorted(PR.mid.unique())).sample(n=a.n, random_state=0))
        PR = PR[PR.mid.isin(keep)]; M = M[M.index.isin(keep)]; C = C[C.mid.isin(keep)]; S = S[S.mid.isin(keep)]
    PR = PR[(~PR.in_pool) | PR.is_truth].copy()
    PR['pid'] = -np.arange(1, len(PR) + 1)
    Sg = {m: spectra_of(g) for m, g in S.groupby('mid', sort=False)}
    print('loaded', f'{time.time() - t0:.0f}s', flush=True)
    # ---------------- neural for products (all of them, then pre-gate)
    feat, nets, torch = neural_models()
    print('models', f'{time.time() - t0:.0f}s', flush=True)
    st = C.groupby('mid')
    pool_stats = {}
    for tag in ('nn', 'nn_ctrl'):
        pool_stats[tag] = st[tag].agg(['mean', 'std'])
    nn_long, keep_rows, fp_cache = [], [], {}
    with Pool(a.procs) as pool:
        for smi, fp in pool.imap_unordered(_fp_job, PR.smiles.unique().tolist(), chunksize=64):
            if fp is not None:
                fp_cache[smi] = fp
    print('fingerprints', len(fp_cache), f'{time.time() - t0:.0f}s', flush=True)
    for i, (mid, g) in enumerate(PR.groupby('mid', sort=False)):
        smis = g.smiles.tolist()
        ok = []
        for s in smis:
            ok.append(s in fp_cache)
        g = g[np.array(ok)]
        if not len(g):
            continue
        res = {}
        try:
            for tag, (net, cfg) in nets.items():
                res[tag] = L.neural_per_spectrum(net, feat, cfg, Sg[mid], g.smiles.tolist(), torch, fp_cache=fp_cache)
        except ValueError:
            continue
        z = 0
        for tag in ('nn', 'nn_ctrl'):
            mu, sd = pool_stats[tag].loc[mid]
            z = z + 0.5 * (res[tag][1].mean(0) - mu) / (sd + 1e-9)
        sel = set()
        for k in (3, 6, 20):                      # pre-gate per parent depth k (products of parents <= k)
            ix = np.where(g.prank.values <= k)[0]
            sel |= set(ix[np.argsort(-z[ix])[:a.npre]].tolist())
        order = np.array(sorted(sel, key=lambda j: -z[j]), int)
        g = g.iloc[order]
        keep_rows.append(g.assign(pre_z=z[order]))
        for tag in ('nn', 'nn_ctrl'):
            sidx, SC, COS, FP = res[tag]
            for si, s_ in enumerate(sidx):
                for jj, j in enumerate(order):
                    nn_long.append((mid, int(g.pid.values[jj]), int(s_), tag, float(SC[si, j]), float(COS[si, j]), float(FP[si, j])))
        if (i + 1) % 300 == 0:
            print(f'neural {i + 1} {time.time() - t0:.0f}s', flush=True)
    G = pd.concat(keep_rows, ignore_index=True)
    NL = pd.DataFrame(nn_long, columns=['mid', 'pid', 'spec', 'tag', 'sc', 'cos', 'fp'])
    NW = None
    for tag in ('nn', 'nn_ctrl'):
        x = NL[NL.tag == tag].drop(columns='tag').rename(columns={'sc': tag, 'cos': tag + '_cos', 'fp': tag + '_fp'})
        NW = x if NW is None else NW.merge(x, on=['mid', 'pid', 'spec'], how='outer')
    print('products after pre-gate', len(G), 'truth kept', int(G.is_truth.sum()), f'{time.time() - t0:.0f}s', flush=True)
    # ---------------- RR8 for kept products
    jobs = [(mid, g.pid.tolist(), g.smiles.tolist(), Sg[mid]) for mid, g in G.groupby('mid', sort=False)]
    jobs.sort(key=lambda j: -len(j[1]) * len(j[3]))
    names, _ = L.rr_names(rf)
    rows, errs = [], []
    with Pool(a.procs, initializer=_init_rr) as pool:
        for n, (mid, pids, specs, rr, e) in enumerate(pool.imap_unordered(_rr_job, jobs, chunksize=1)):
            if e:
                errs.append(e); continue
            for si, s_ in enumerate(specs):
                for ci, p in enumerate(pids):
                    rows.append((mid, p, s_, *rr[si, ci]))
            if (n + 1) % 300 == 0:
                print(f'rr8 {n + 1}/{len(jobs)} {time.time() - t0:.0f}s errors {len(errs)}', flush=True)
    RS = pd.DataFrame(rows, columns=['mid', 'pid', 'spec'] + names)
    print('rr8 rows', len(RS), 'errors', len(errs), errs[:3], flush=True)
    smode = S[['mid', 'spec', 'mode']].assign(mode=lambda d: d['mode'].str.lower())
    TG = RS.merge(NW, on=['mid', 'pid', 'spec'], how='left').merge(smode, on=['mid', 'spec'], how='left')
    SP = pd.read_parquet(f'{HB}/bench_hard_spec.parquet', columns=['mid', 'pid', 'spec', 'mode'] + names + list(L.NN_COLS))
    SP = SP[SP.mid.isin(M.index)]; SP['mode'] = SP['mode'].str.lower()
    AG = aggregate_long(pd.concat([SP, TG[SP.columns]], ignore_index=True), rf)
    # ---------------- candidate table
    P = pd.read_parquet(f'{ROOT}/ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet', columns=['key', 'formula'])
    Cp = C[['mid', 'pid', 'is_truth', 'key', 'smiles', 'formula', 'mass']].assign(origin='pool')
    Gp = G[['mid', 'pid', 'is_truth', 'key', 'smiles', 'prank', 'p_modcos', 'tani_p', 'n_parents', 'pre_z']].assign(origin='gen')
    Gp['is_truth'] = Gp.is_truth.astype(int)
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    gm = [Chem.MolFromSmiles(s) for s in Gp.smiles]
    Gp['formula'] = [CalcMolFormula(m) for m in gm]; Gp['mass'] = [ExactMolWt(m) for m in gm]
    D = pd.concat([Cp, Gp], ignore_index=True).merge(AG, on=['mid', 'pid'], how='inner')
    D['mass_ppm'] = (D.mass - D.mid.map(M.target_mass)) / D.mid.map(M.target_mass) * 1e6
    D['sanpier_key'] = D.mid.map(M.sanpier_key); D['truth_pool_key'] = D.mid.map(dict(zip(M.index, P.key.values[M.truth_pid])))
    D['truth_copy'] = (D.key == D.sanpier_key) | (D.key == D.truth_pool_key)
    # ---------------- analog features vs the top-20 parents
    R = pd.read_parquet(a.parents).sort_values(['mid', 'prank']).drop_duplicates(['mid', 'pskey'])
    R['prank'] = R.groupby('mid').cumcount() + 1
    R = R[R.prank <= KP]
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    pf = {m: ([gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in g.psmiles], g.modcos.values) for m, g in R.groupby('mid')}
    TAN = np.full((len(D), KP), np.nan); MC = np.full((len(D), KP), np.nan)
    for i, (m, s) in enumerate(zip(D.mid.values, D.smiles.values)):
        if m not in pf:
            continue
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        fps, mc = pf[m]
        t = DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(mol), fps)
        TAN[i, :len(t)] = t; MC[i, :len(t)] = mc
    for k in range(KP):
        D[f'tp{k + 1}'] = TAN[:, k]; D[f'mc{k + 1}'] = MC[:, k]
    D.to_parquet(f'{OUT}/cands{a.tag}.parquet')
    print('cands', D.shape, D.groupby('origin').size().to_dict(), f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
