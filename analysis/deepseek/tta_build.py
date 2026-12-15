"""TTA bench builder: first-stage neural scores under several query-spectrum views.

Instrument: analysis/hardbench (np stratum, n=2342). Molecule = competition-train structure in the
sanpier molecular holdout (molecules.parquet split == 'validation'), so
best_validation_model.pt never saw it; official key is a COCONUT/LOTUS natural product.
Candidates = every pool structure (ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet,
710,701 rows, mass-sorted) within +-10 ppm of the neutral mass estimated from the measured
precursors (win_lo/win_hi, truth_pid from work/hardbench/bench_hard_mols.parquet).
This is the FIRST-STAGE window: no cap, no popularity pre-cut.

Views (see VIEWS): base, peak dropout x2 seeds, linear vs sqrt intensity, top-25 peaks,
precursor peak removed, +-1.5 ppm m/z jitter x2 seeds.

Output: analysis/deepseek/work/tta/cands.parquet with one row per (mid, pid):
  is_truth, pop, n_view_scored, s_<view>  (raw scorer = cos/temp + fp weight, mean over spectra)
Cache: analysis/deepseek/work/tta/fp.npz  (packed 2048-bit fingerprints of every window pid)

Run: python analysis/deepseek/tta_build.py [--limit N] [--procs 14] [--threads 12]
"""
import argparse
import importlib.util
import json
import os
import sys
import time
import types
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = r'C:/Users/adity/Downloads/Enveda'
SAN = f'{ROOT}/ext/sanpier__casmi-spectrum-model-v1'
POOL = f'{ROOT}/ext/ahmedberatozer__casmi26-v2-pool'
POPD = f'{ROOT}/ext/dmitriigluzdov__casmi26-pubchem-popularity-prior'
HB = f'{ROOT}/work/hardbench'
OUT = f'{ROOT}/analysis/deepseek/work/tta'
PPM = 10.0
POP_MU = 0.15
SAN_ADDUCT = {'[M+CH2O2-H]-': '[M+FA-H]-', '[M-H2O+H]+': '[M+H-H2O]+'}
NIST_LIBS = ('nist', 'nist14')
PANEL_LIBS = ('enveda-np-examples',)

VIEWS = ['base', 'drop20a', 'drop20b', 'linear', 'top25', 'noprec', 'jit15a', 'jit15b']


def san_mod():
    pk = types.ModuleType('_tta_san')
    pk.__path__ = [SAN]
    sys.modules['_tta_san'] = pk
    out = {}
    for n in ('features', 'model'):
        sp = importlib.util.spec_from_file_location('_tta_san.' + n, os.path.join(SAN, n + '.py'))
        m = importlib.util.module_from_spec(sp)
        sys.modules[sp.name] = m
        sp.loader.exec_module(m)
        out[n] = m
    return out


# ------------------------------------------------------------------ fingerprints (parallel, cached)
_FEAT = None


def _init_fp():
    global _FEAT
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    _FEAT = san_mod()['features']


def _fp_job(job):
    pid, smi = job
    try:
        return pid, np.packbits(_FEAT.structure(smi, 2048)[-1].astype(np.uint8))
    except Exception:
        return pid, None


def stage_fp(pids, smis, procs):
    path = f'{OUT}/fp.npz'
    old = np.load(path, allow_pickle=False) if os.path.exists(path) else None
    if old is not None and set(pids.tolist()) <= set(old['pids'].tolist()):
        print('fp cache hit', len(old['pids']), flush=True)
        return old['pids'], old['fp'], old['ok']
    t0 = time.time()
    FP = np.zeros((len(pids), 256), np.uint8)
    ok = np.zeros(len(pids), bool)
    pos = {int(p): i for i, p in enumerate(pids)}
    todo = pids
    if old is not None:                      # keep what the earlier (smaller) run already did
        oldpos = {int(p): i for i, p in enumerate(old['pids'])}
        have = np.array([p for p in pids.tolist() if p in oldpos], np.int64)
        if len(have):
            FP[[pos[p] for p in have]] = old['fp'][[oldpos[p] for p in have]]
            ok[[pos[p] for p in have]] = old['ok'][[oldpos[p] for p in have]]
        todo = np.array([p for p in pids.tolist() if p not in oldpos], np.int64)
        print('fp cache merge: have', len(have), 'new', len(todo), flush=True)
    if len(todo):
        with Pool(procs, initializer=_init_fp) as pool:
            for n, (pid, b) in enumerate(pool.imap_unordered(_fp_job, ((int(p), smis[p]) for p in todo), chunksize=128)):
                if b is not None:
                    FP[pos[pid]] = b
                    ok[pos[pid]] = True
                if (n + 1) % 25000 == 0:
                    print(f'  fp {n + 1}/{len(todo)} {time.time() - t0:.0f}s', flush=True)
    np.savez(path, pids=pids, fp=FP, ok=ok)
    print(f'fp done {ok.sum()}/{len(pids)} {time.time() - t0:.0f}s', flush=True)
    return pids, FP, ok


# ------------------------------------------------------------------ views
def _seed(view):
    return zlib.crc32(view.encode()) & 0x7fffffff


def peaks_view(mz, it, prec, view, max_peaks=96):
    """Copy of features.peaks with one augmentation applied to the query spectrum."""
    mz = np.asarray(mz, np.float32).reshape(-1)
    it = np.asarray(it, np.float32).reshape(-1)
    if len(mz) != len(it):
        raise ValueError('len')
    keep = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
    mz, it = mz[keep], it[keep]
    if not len(mz):
        raise ValueError('No valid peaks')
    if view.startswith('drop'):
        frac = 0.20
        rng = np.random.default_rng(_seed(view))
        k = max(3, int(round(len(mz) * (1 - frac))))
        idx = np.sort(rng.choice(len(mz), size=min(k, len(mz)), replace=False))
        mz, it = mz[idx], it[idx]
    elif view == 'noprec':
        tol = max(0.02, float(prec) * 2e-5)
        keep = np.abs(mz - float(prec)) > tol
        if keep.sum() >= 3:
            mz, it = mz[keep], it[keep]
    elif view.startswith('jit'):
        ppm = 1.5
        rng = np.random.default_rng(_seed(view))
        mz = (mz * (1.0 + rng.uniform(-ppm, ppm, len(mz)) * 1e-6)).astype(np.float32)
    top = 25 if view == 'top25' else max_peaks
    ix = np.argsort(-it, kind='stable')[:top]
    ix = ix[np.argsort(mz[ix], kind='stable')]
    mz, it = mz[ix], it[ix]
    it = it / it.max()
    inten = it if view == 'linear' else np.sqrt(it)
    out = np.zeros((max_peaks, 4), np.float32)
    out[:len(mz)] = np.stack([mz / 1000.0, inten, np.log1p(100 * it) / np.log(101), (float(prec) - mz) / 1000.0], 1)
    return out, len(mz)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--procs', type=int, default=14)
    ap.add_argument('--threads', type=int, default=12)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshard', type=int, default=1)
    ap.add_argument('--assemble', type=int, default=1)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    import torch
    mods = san_mod()
    feat, cfg = mods['features'], json.load(open(f'{SAN}/config.json'))
    net = mods['model'].SpectrumCandidateModel(cfg)
    net.load_state_dict(torch.load(f'{SAN}/best_validation_model.pt', map_location='cpu', weights_only=True)['state_dict'])
    net.eval()
    torch.set_num_threads(a.threads)

    M = pd.read_parquet(f'{HB}/bench_hard_mols.parquet')
    M = M[M.stratum == 'np'].reset_index(drop=True)
    S = pd.read_parquet(f'{HB}/bench_hard_spectra.parquet')
    S = S[S.mid.isin(set(M.mid))]
    # no NIST (task rule); drop the competition NP panel spectra (our own tuning set)
    bad = S.ingest_lib.astype(str).str.lower().str.contains('nist')
    assert not bad.any(), f'NIST rows present: {S.loc[bad, "ingest_lib"].unique()}'
    S = S[~S.ingest_lib.isin(PANEL_LIBS)]
    if a.limit:
        M = M.iloc[:a.limit].reset_index(drop=True)
        S = S[S.mid.isin(set(M.mid))]
    if a.nshard > 1:
        M = M.iloc[a.shard::a.nshard].reset_index(drop=True)
        S = S[S.mid.isin(set(M.mid))]
    P = pd.read_parquet(f'{POOL}/pool_meta.parquet', columns=['smiles'])
    pop = (np.load(f'{POPD}/pool_lsid.npy').astype(np.float64) + np.load(f'{POPD}/pool_lpmid.npy').astype(np.float64))
    assert len(pop) == len(P), (len(pop), len(P))

    pids = np.unique(np.concatenate([np.arange(lo, hi) for lo, hi in zip(M.win_lo, M.win_hi)]))
    print('molecules', len(M), 'window pids', len(pids), flush=True)
    pids, FP, ok = stage_fp(pids, P.smiles.values, a.procs)
    pos = {int(p): i for i, p in enumerate(pids)}
    Sg = {m: g for m, g in S.groupby('mid', sort=False)}

    rows, t0, skipped = [], time.time(), dict(no_spec=0, truth_fp_fail=0, no_view=0)
    parts_dir = f'{OUT}/parts' + (f'_s{a.shard}' if a.nshard > 1 else '')
    os.makedirs(parts_dir, exist_ok=True)
    done_mids = set()
    for f in sorted(os.listdir(parts_dir)):
        if f.endswith('.parquet'):
            done_mids |= set(pd.read_parquet(f'{parts_dir}/{f}', columns=['mid']).mid.unique())
    if done_mids:
        print('resume: already done', len(done_mids), flush=True)
    cols = ['mid', 'pid', 'is_truth', 'pop'] + [f's_{v}' for v in VIEWS] + [f'n_{v}' for v in VIEWS]
    n_part = 1 + max([int(f[5:9]) for f in os.listdir(parts_dir) if f.endswith('.parquet')] or [-1])

    def flush():
        nonlocal rows, n_part
        if not rows:
            return
        pd.DataFrame(rows, columns=cols).to_parquet(f'{parts_dir}/part_{n_part:04d}.parquet', index=False)
        n_part += 1
        rows = []

    with torch.inference_mode():
        for i, m in enumerate(M.itertuples()):
            if m.mid in done_mids:
                continue
            win = np.arange(m.win_lo, m.win_hi)
            wp = np.array([p for p in win if ok[pos[p]]], np.int64)
            if m.truth_pid not in set(wp.tolist()):
                skipped['truth_fp_fail'] += 1
                continue
            sp = Sg.get(m.mid)
            if sp is None or not len(sp):
                skipped['no_spec'] += 1
                continue
            F = torch.tensor(np.unpackbits(FP[[pos[p] for p in wp]], axis=1).astype(np.float32))
            Mz = net.encode_molecules(F)
            acc = np.zeros((len(VIEWS), len(wp)), np.float32)
            got = np.zeros(len(VIEWS), int)
            spec_meta = []
            for r in sp.itertuples():
                try:
                    mt, ad = feat.metadata(r.prec, SAN_ADDUCT.get(r.adduct, r.adduct), r.mode, r.ce_ev)
                except (ValueError, TypeError):
                    continue
                spec_meta.append((r.mz, r.it, r.prec, mt, ad))
            for vi, view in enumerate(VIEWS):
                rec, n, mtv, adv = [], [], [], []
                for (mz, it, prec, mt, ad) in spec_meta:
                    try:
                        pk_, npk = peaks_view(mz, it, prec, view, cfg['max_peaks'])
                    except (ValueError, TypeError):
                        continue
                    if npk < cfg['min_peaks']:
                        continue
                    rec.append(pk_)
                    n.append(npk)
                    mtv.append(mt)
                    adv.append(ad)
                if not rec:
                    skipped['no_view'] += 1
                    continue
                Z, Pp = net.encode_spectra(torch.tensor(np.stack(rec)), torch.tensor(n),
                                           torch.tensor(np.stack(mtv)), torch.tensor(adv))
                sc = (Z @ Mz.T).numpy() / cfg['temperature'] + cfg['fp_score_weight'] * (Pp @ F.T / cfg['fp_bits']).numpy()
                acc[vi] = sc.mean(0)
                got[vi] = len(rec)
            ti = int(np.where(wp == m.truth_pid)[0][0])
            for j, p in enumerate(wp):
                rows.append((m.mid, int(p), int(j == ti), float(pop[p]), *[float(acc[vi, j]) for vi in range(len(VIEWS))],
                             *[int(got[vi]) for vi in range(len(VIEWS))]))
            if (i + 1) % 100 == 0:
                flush()
                print(f'  mol {i + 1}/{len(M)} {time.time() - t0:.0f}s', flush=True)
            if (i + 1) % 200 == 0:
                import gc
                gc.collect()
    flush()
    if not a.assemble:
        print('shard done', f'{time.time() - t0:.0f}s', skipped, flush=True)
        return
    import glob
    parts = sorted(glob.glob(f'{OUT}/parts*/*.parquet'))
    C = pd.concat([pd.read_parquet(f) for f in parts], ignore_index=True)
    cols = ['mid', 'pid', 'is_truth', 'pop'] + [f's_{v}' for v in VIEWS] + [f'n_{v}' for v in VIEWS]
    C = C[cols]
    C.to_parquet(f'{OUT}/cands.parquet', index=False)
    json.dump(dict(views=VIEWS, molecules=int(C.mid.nunique()), rows=len(C), skipped=skipped,
                   pop_mu=POP_MU, ppm=PPM), open(f'{OUT}/build_meta.json', 'w'))
    print('written', len(C), 'rows', C.mid.nunique(), 'molecules', skipped, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
