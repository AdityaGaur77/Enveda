"""HARD ISOMER BENCH (2026-11-06): clean natural-product holdout molecules + the pipeline-like pool window as rivals.

Molecules: competition-train structures in the sanpier/casmi-spectrum-model-v1 molecular holdout
(molecules.parquet split == 'validation'; best_validation_model.pt never saw them), whose official InChIKey14 is a
COCONUT-2026 or LOTUS natural product (stratum 'np'). The enveda-180 (timsTOF) holdout holds ~0 natural products, so a
secondary stratum 'tims' = random enveda-180 holdout molecules (not NPs) is added for an instrument check.
Identity check: the sanpier key of the truth (stereo-stripped tautomer-canonical InChIKey14, recomputed with the
kit's own features.structure) must be in the validation split and NOT in the train split.

Rivals = what the pipeline's engine sees: every pool structure (train structures + COCONUT, 710,701, pool_meta.parquet)
within +-10 ppm of the neutral mass estimated from the measured precursors (median over spectra; v4b chem.neutral_mass),
ordered by an engine proxy = z(sanpier best_validation neural score over the window) + 0.15 * pool popularity
(the v19 re-rank formula of the frozen pipeline, with the neural score standing in for the v4b ranker score), capped
at the top CAP (60); the truth is always kept (truth_in_cap records whether the proxy would have kept it).
SMILES of every candidate, truth included, come from the pool (same normalisation for truth and rivals).

Stages (cached in the scratchpad, rerun skips finished stages):
  select   -> mols.pkl-free json + spectra parquet         structures -> fingerprints of all window structures (Pool)
  neural   -> window scores (torch, 1 process)             rr8 -> fragment features per spectrum + RR8 model score (Pool)
  assemble -> work/hardbench/bench_hard.parquet (+ bench_hard_spec.parquet, bench_hard_mols.parquet)

python analysis/hardbench/build_bench.py [--procs 14] [--n-tims 600]
"""
import argparse
import importlib.util
import json
import os
import sys
import time
import types
from multiprocessing import Pool

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = 'C:/Users/adity/Downloads/Enveda'
E = f'{ROOT}/ext'
SAN = f'{E}/sanpier__casmi-spectrum-model-v1'
OUT = f'{ROOT}/work/hardbench'
TMP = ('C:/Users/adity/AppData/Local/Temp/claude/61480f565c2418a6/d7acc883-a8d6-48c8-8072-f6d36e7ab807/'
       'scratchpad/hardbench')
VENDOR = f'{ROOT}/analysis/hardbench/vendor'
PPM = 10.0
CAP = 60
POP_MU = 0.15           # pipeline v19 re-rank weight
MAX_SPEC = 48           # spectra per molecule (round-robin over adduct x CE groups)
TEST_ADDUCTS = ["[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+",
                "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-"]
SAN_ADDUCT = {'[M+CH2O2-H]-': '[M+FA-H]-', '[M-H2O+H]+': '[M+H-H2O]+'}   # sanpier kit spelling


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def chem_mod():
    sp = importlib.util.spec_from_file_location('_v4b_chem', f'{E}/ahmedberatozer__casmi26-v4b-models/code/casmi/chem.py')
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return m


def san_mod():
    pk = types.ModuleType('_hb_san'); pk.__path__ = [SAN]; sys.modules['_hb_san'] = pk
    out = {}
    for n in ('features', 'model'):
        sp = importlib.util.spec_from_file_location('_hb_san.' + n, os.path.join(SAN, n + '.py'))
        m = importlib.util.module_from_spec(sp); sys.modules[sp.name] = m; sp.loader.exec_module(m)
        out[n] = m
    return out


# ------------------------------------------------------------------------------------------------ stage: select
def stage_select(a):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog('rdApp.*')
    chem = chem_mod()
    mo = pd.read_parquet(f'{SAN}/molecules.parquet', columns=['key', 'split'])
    hold, trn = set(mo.key[mo.split == 'validation']), set(mo.key[mo.split == 'train'])
    npk = set(pd.read_parquet(f'{E}/yangkuangou__coconut-2026-10-casmi26-keys/coconut_casmi26_keys.parquet',
                              columns=['official_key14']).official_key14.astype(str))
    npk |= set(pd.read_parquet(f'{E}/lotus/lotus_ik14_counts.parquet').index.astype(str).str[:14])
    lib = pq.read_table(f'{ROOT}/data/train.parquet', columns=['ingest_lib', 'inchikey14']).to_pandas()
    lib = lib[lib.inchikey14.isin(hold)]
    np_keys = sorted(set(lib.inchikey14) & npk)
    tims_all = sorted(set(lib.inchikey14[lib.ingest_lib == 'enveda-180']) - npk)
    rng = np.random.default_rng(0)
    tims_keys = sorted(rng.choice(tims_all, size=min(a.n_tims, len(tims_all)), replace=False).tolist())
    stratum = {k: 'np' for k in np_keys}
    stratum.update({k: 'tims' for k in tims_keys})
    log('holdout keys', len(hold), '| NP holdout', len(np_keys), '| enveda-180 holdout non-NP', len(tims_all),
        '-> tims sample', len(tims_keys))
    cols = ['ingest_lib', 'inchikey14', 'normalized_smiles', 'molecular_formula', 'adduct', 'ionization_mode',
            'instrument_type', 'precursor_mz', 'precursor_error_ppm', 'collision_energy_ev', 'ms2_mzs',
            'ms2_normalized_intensities', 'num_peaks']
    t = pq.read_table(f'{ROOT}/data/train.parquet', columns=cols,
                      filters=[('inchikey14', 'in', list(stratum)), ('num_peaks', '>=', 3)]).to_pandas()
    t = t[t.adduct.isin(TEST_ADDUCTS)]
    log('spectra read', len(t))
    P = pd.read_parquet(f'{E}/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet', columns=['key', 'smiles', 'formula', 'mass', 'src'])
    pmass, pkey = P.mass.values, P.key.values
    san = san_mod()['features']
    mols, spec_rows, drop = [], [], dict(no_parse=0, sanpier_key_not_holdout=0, sanpier_key_in_train=0,
                                          truth_not_in_window=0, no_spectra=0)
    for k, sp in t.groupby('inchikey14', sort=True):
        smi = sp.normalized_smiles.iloc[0]
        try:
            skey = san.structure(smi)[0]
        except Exception:
            drop['no_parse'] += 1; continue
        if skey in trn:
            drop['sanpier_key_in_train'] += 1; continue
        if skey not in hold:
            drop['sanpier_key_not_holdout'] += 1; continue
        nm = chem.neutral_mass(sp.precursor_mz.values.astype(np.float64), sp.adduct.values)
        nm = nm[np.isfinite(nm)]
        if not len(nm):
            drop['no_spectra'] += 1; continue
        target = float(np.median(nm))
        tol = target * PPM * 1e-6
        lo, hi = int(np.searchsorted(pmass, target - tol)), int(np.searchsorted(pmass, target + tol, 'right'))
        w = np.where(pkey[lo:hi] == k)[0]
        if not len(w):
            drop['truth_not_in_window'] += 1; continue
        # spectra: round-robin over (adduct, CE) groups, most peaks first inside a group
        sp = sp.copy()
        sp['ce'] = [float(np.mean(c)) if c is not None and len(c) else np.nan for c in sp.collision_energy_ev]
        sp['grp'] = sp.adduct + '|' + sp.ce.round(0).astype(str)
        sp = sp.sort_values(['grp', 'num_peaks'], ascending=[True, False])
        sp['rr'] = sp.groupby('grp').cumcount()
        sp = sp.sort_values(['rr', 'grp']).head(MAX_SPEC)
        mid = f'hb:{k}'
        for j, r in enumerate(sp.itertuples()):
            spec_rows.append(dict(mid=mid, spec=j, adduct=r.adduct, mode=r.ionization_mode, instrument=str(r.instrument_type) if r.instrument_type is not None else 'unknown',
                                  ingest_lib=r.ingest_lib, prec=float(r.precursor_mz), ce=float(r.ce) if np.isfinite(r.ce) else np.nan,
                                  ce_ev=np.asarray(r.collision_energy_ev if r.collision_energy_ev is not None else [], np.float64),
                                  mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                                  prec_err_ppm=float(r.precursor_error_ppm) if r.precursor_error_ppm is not None else np.nan))
        m = Chem.MolFromSmiles(smi)
        try:
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=m) if m is not None else ''
        except Exception:
            scaf = ''
        libs = sp.ingest_lib.value_counts()
        mols.append(dict(mid=mid, key=k, sanpier_key=skey, stratum=stratum[k], truth_smiles_train=smi,
                         formula_train=sp.molecular_formula.iloc[0], target_mass=target,
                         win_lo=lo, win_hi=hi, truth_pid=int(lo + w[0]), n_window=hi - lo, n_spectra_total=int(len(nm)),
                         n_spectra=len(sp), ingest_lib=libs.index[0], n_libs=len(libs),
                         instrument=str(sp.instrument_type.fillna('unknown').value_counts().index[0]), scaffold=scaf,
                         truth_src=int(P.src.values[lo + w[0]])))
    M = pd.DataFrame(mols)
    S = pd.DataFrame(spec_rows)
    log('molecules kept', len(M), M.stratum.value_counts().to_dict(), '| dropped', drop, '| spectra', len(S))
    M.to_parquet(f'{TMP}/mols.parquet'); S.to_parquet(f'{TMP}/spectra.parquet')
    json.dump(drop, open(f'{TMP}/select_drops.json', 'w'))


# -------------------------------------------------------------------------------------------- stage: structures
_FEAT = None


def _init_struct():
    global _FEAT
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    _FEAT = san_mod()['features']


def _struct(job):
    pid, smi = job
    try:
        k, _, form, _, fp = _FEAT.structure(smi, 2048)
        return pid, k, np.packbits(fp.astype(np.uint8))
    except Exception:
        return pid, '', None


def stage_structures(a):
    M = pd.read_parquet(f'{TMP}/mols.parquet')
    pids = np.unique(np.concatenate([np.arange(lo, hi) for lo, hi in zip(M.win_lo, M.win_hi)]))
    P = pd.read_parquet(f'{E}/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet', columns=['smiles'])
    smi = P.smiles.values
    log('window structures to fingerprint', len(pids))
    FP = np.zeros((len(pids), 256), np.uint8); ok = np.zeros(len(pids), bool); skeys = np.empty(len(pids), object)
    pos = {p: i for i, p in enumerate(pids)}
    t0 = time.time()
    with Pool(a.procs, initializer=_init_struct) as pool:
        for n, (pid, k, fp) in enumerate(pool.imap_unordered(_struct, ((int(p), smi[p]) for p in pids), chunksize=256)):
            i = pos[pid]
            if fp is not None:
                FP[i] = fp; ok[i] = True; skeys[i] = k
            if (n + 1) % 50000 == 0:
                log(f'  {n + 1}/{len(pids)} {time.time() - t0:.0f}s')
    np.savez(f'{TMP}/struct.npz', pids=pids, fp=FP, ok=ok, skey=skeys.astype(str))
    log('fingerprinted', ok.sum(), 'of', len(pids), f'{time.time() - t0:.0f}s')


# ------------------------------------------------------------------------------------------------ stage: neural
def stage_neural(a):
    import torch
    mods = san_mod()
    feat, cfg = mods['features'], json.load(open(f'{SAN}/config.json'))
    net = mods['model'].SpectrumCandidateModel(cfg)
    net.load_state_dict(torch.load(f'{SAN}/best_validation_model.pt', map_location='cpu', weights_only=True)['state_dict'])
    net.eval(); torch.set_num_threads(a.procs)
    M = pd.read_parquet(f'{TMP}/mols.parquet'); S = pd.read_parquet(f'{TMP}/spectra.parquet')
    st = np.load(f'{TMP}/struct.npz', allow_pickle=False)
    pos = {int(p): i for i, p in enumerate(st['pids'])}
    FP, ok = st['fp'], st['ok']
    pop = (np.load(f'{E}/dmitriigluzdov__casmi26-pubchem-popularity-prior/pool_lsid.npy').astype(np.float64) +
           np.load(f'{E}/dmitriigluzdov__casmi26-pubchem-popularity-prior/pool_lpmid.npy').astype(np.float64))
    Sg = {m: g for m, g in S.groupby('mid', sort=False)}
    res, per_spec, t0 = [], [], time.time()
    with torch.inference_mode():
        for i, m in enumerate(M.itertuples()):
            sp = Sg[m.mid]
            rec, sidx = [], []
            for r in sp.itertuples():
                try:
                    pk, n = feat.peaks(r.mz, r.it, r.prec, cfg['max_peaks'])
                    if n < cfg['min_peaks']:
                        continue
                    mt, ad = feat.metadata(r.prec, SAN_ADDUCT.get(r.adduct, r.adduct), r.mode, r.ce_ev)
                    rec.append((pk, n, mt, ad)); sidx.append(r.spec)
                except (ValueError, TypeError):
                    continue
            pids = np.array([p for p in range(m.win_lo, m.win_hi) if ok[pos[p]]], np.int64)
            if not rec or m.truth_pid not in set(pids.tolist()):
                continue
            F = torch.tensor(np.unpackbits(FP[[pos[p] for p in pids]], axis=1).astype(np.float32))
            Mz = net.encode_molecules(F)
            Z, Pp = net.encode_spectra(torch.tensor(np.stack([r[0] for r in rec])), torch.tensor([r[1] for r in rec]),
                                       torch.tensor(np.stack([r[2] for r in rec])), torch.tensor([r[3] for r in rec]))
            cos, fp = (Z @ Mz.T).numpy(), (Pp @ F.T / cfg['fp_bits']).numpy()
            sc = cos / cfg['temperature'] + cfg['fp_score_weight'] * fp          # [n_spec, n_cand]
            nn = sc.mean(0)
            pp = pop[pids]
            eng = (nn - nn.mean()) / (nn.std() + 1e-9) + POP_MU * pp
            order = np.argsort(-eng, kind='stable')
            ti = int(np.where(pids == m.truth_pid)[0][0])
            trank = int(np.where(order == ti)[0][0]) + 1
            keep = order[:CAP]
            if ti not in set(keep.tolist()):
                keep = np.concatenate([keep, [ti]])
            for j, c in enumerate(keep):
                res.append((m.mid, int(pids[c]), j + 1, float(nn[c]), float(cos[:, c].mean()), float(fp[:, c].mean()),
                            float(eng[c]), float(pp[c]), int(c == ti)))
            for si, s_ in enumerate(sidx):
                for c in keep:
                    per_spec.append((m.mid, int(pids[c]), int(s_), float(sc[si, c]), float(cos[si, c]), float(fp[si, c])))
            M.loc[m.Index, 'truth_win_rank'] = trank
            M.loc[m.Index, 'n_window_scored'] = len(pids)
            if (i + 1) % 250 == 0:
                log(f'  neural {i + 1}/{len(M)} {time.time() - t0:.0f}s')
    C = pd.DataFrame(res, columns=['mid', 'pid', 'eng_rank', 'nn', 'nn_cos', 'nn_fp', 'eng', 'pop', 'is_truth'])
    PS = pd.DataFrame(per_spec, columns=['mid', 'pid', 'spec', 'nn', 'nn_cos', 'nn_fp'])
    C.to_parquet(f'{TMP}/cands.parquet'); PS.to_parquet(f'{TMP}/nn_spec.parquet'); M.to_parquet(f'{TMP}/mols_nn.parquet')
    log('neural done: molecules', C.mid.nunique(), 'rows', len(C), f'{time.time() - t0:.0f}s')


# -------------------------------------------------------------------------------------------------- stage: rr8
_RR = {}


def _init_rr():
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    os.environ.setdefault('NUMBA_CACHE_DIR', f'{TMP}/numba')
    sys.path.insert(0, VENDOR)
    import frag_rescore as frag
    import rr_features as rf
    import rr_overlay as ov
    import lightgbm as lgb
    frag.warmup()
    _RR.update(frag=frag, rf=rf, ov=ov, booster=lgb.Booster(model_file=f'{VENDOR}/rr8_model.txt'))


def _rr_job(job):
    """job = (mid, [pid], [smiles], [spectra dicts with 'spec']) -> (per-spectrum rows, per-candidate rows)."""
    mid, pids, smis, spectra = job
    frag, rf, ov, bst = _RR['frag'], _RR['rf'], _RR['ov'], _RR['booster']
    cache, fcache = {}, {}
    try:
        F = ov.model_features(rf, frag, spectra, smis, cache, fcache)       # exactly the deployed RR8 input
        rr = bst.predict(F)
        Xm = F[:, :rf.N_FEATURES]
        m1 = F[:, 2 * rf.N_FEATURES]; m2 = F[:, 2 * rf.N_FEATURES + 1]
        cand = [(mid, int(p), float(s), *map(float, x), float(a_), float(b_)) for p, s, x, a_, b_ in zip(pids, rr, Xm, m1, m2)]
        spec = []
        for s in spectra:
            X = rf.features_for_list([s], smis, cache)
            f1 = frag.score_molecule([s], smis, cfg=None, cache=fcache)
            f2 = frag.score_molecule([s], smis, cfg=frag.BASELINE_CFG, cache=fcache)
            for p, x, a_, b_ in zip(pids, X, f1, f2):
                spec.append((mid, int(p), int(s['spec']), *map(float, x), np.nan if a_ is None else float(a_),
                             np.nan if b_ is None else float(b_)))
        return cand, spec, None
    except Exception as exc:
        return [], [], f'{mid}: {type(exc).__name__}: {exc}'


def stage_rr8(a):
    sys.path.insert(0, VENDOR)
    import rr_features as rf
    C = pd.read_parquet(f'{TMP}/cands.parquet'); S = pd.read_parquet(f'{TMP}/spectra.parquet')
    smi = pd.read_parquet(f'{E}/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet', columns=['smiles']).smiles.values
    Sg = {m: g for m, g in S.groupby('mid', sort=False)}
    jobs = []
    for mid, g in C.groupby('mid', sort=False):
        sp = [dict(mz=r.mz, it=r.it, prec=r.prec, adduct=r.adduct, mode=1 if str(r.mode).lower() == 'positive' else -1,
                   spec=r.spec) for r in Sg[mid].itertuples()]
        jobs.append((mid, g.pid.tolist(), [smi[p] for p in g.pid], sp))
    jobs.sort(key=lambda j: -len(j[1]) * len(j[3]))           # big jobs first
    cand, spec, errs, t0 = [], [], [], time.time()
    with Pool(a.procs, initializer=_init_rr) as pool:
        for n, (c, s, e) in enumerate(pool.imap_unordered(_rr_job, jobs, chunksize=1)):
            cand += c; spec += s
            if e:
                errs.append(e)
            if (n + 1) % 250 == 0:
                log(f'  rr8 {n + 1}/{len(jobs)} {time.time() - t0:.0f}s errors {len(errs)}')
    names = rf.FEATURE_NAMES + ['frag_def', 'frag_base']
    pd.DataFrame(cand, columns=['mid', 'pid', 'rr8'] + names).to_parquet(f'{TMP}/rr_cand.parquet')
    pd.DataFrame(spec, columns=['mid', 'pid', 'spec'] + names).to_parquet(f'{TMP}/rr_spec.parquet')
    log('rr8 done', len(cand), 'cand rows', len(spec), 'spec rows', 'errors', len(errs), errs[:3], f'{time.time() - t0:.0f}s')


# --------------------------------------------------------------------------------------------- stage: assemble
def stage_assemble(a):
    M = pd.read_parquet(f'{TMP}/mols_nn.parquet'); C = pd.read_parquet(f'{TMP}/cands.parquet')
    R = pd.read_parquet(f'{TMP}/rr_cand.parquet'); RS = pd.read_parquet(f'{TMP}/rr_spec.parquet')
    NS = pd.read_parquet(f'{TMP}/nn_spec.parquet'); S = pd.read_parquet(f'{TMP}/spectra.parquet')
    P = pd.read_parquet(f'{E}/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet', columns=['key', 'smiles', 'formula', 'mass', 'src'])
    st = np.load(f'{TMP}/struct.npz', allow_pickle=False)
    pos = {int(p): i for i, p in enumerate(st['pids'])}
    C = C.merge(R, on=['mid', 'pid'], how='inner')
    C['key'] = P.key.values[C.pid]; C['smiles'] = P.smiles.values[C.pid]; C['formula'] = P.formula.values[C.pid]
    C['mass'] = P.mass.values[C.pid]; C['src'] = P.src.values[C.pid]
    C = C.merge(M[['mid', 'target_mass', 'stratum', 'truth_pid']], on='mid')
    C['mass_ppm'] = (C.mass - C.target_mass) / C.target_mass * 1e6
    tf = dict(zip(M.mid, P.formula.values[M.truth_pid]))
    C['formula_match_DIAG'] = (C.formula == C.mid.map(tf)).astype(np.int8)     # vs the TRUTH formula: diagnostic only
    lf = C.loc[C.eng_rank == 1].set_index('mid').formula                         # vs the window leader: a usable feature
    C['formula_lead'] = (C.formula == C.mid.map(lf)).astype(np.int8)
    C['formula_share'] = C.groupby(['mid', 'formula']).pid.transform('size') / C.groupby('mid').pid.transform('size')
    # Tanimoto to the window leader (rank 1 of the engine proxy) and to the truth (diagnostic only, never a feature)
    bits = np.unpackbits(st['fp'], axis=1).astype(bool)
    lead = C.loc[C.eng_rank == 1].set_index('mid').pid
    def tani(p, q):
        x, y = bits[pos[p]], bits[pos[q]]
        u = (x | y).sum()
        return float((x & y).sum() / u) if u else 0.0
    C['tani_leader'] = [tani(p, lead[m]) for m, p in zip(C.mid, C.pid)]
    C['tani_truth_DIAG'] = [tani(p, t) for p, t in zip(C.pid, C.truth_pid)]
    C = C.drop(columns=['target_mass', 'truth_pid']).sort_values(['mid', 'eng_rank']).reset_index(drop=True)
    good = C.groupby('mid').is_truth.sum()
    good = good[good == 1].index
    C = C[C.mid.isin(good)]
    M = M[M.mid.isin(good)].copy()
    # per-spectrum table: RR8 fragment features + neural per spectrum + spectrum metadata
    SP = RS.merge(NS, on=['mid', 'pid', 'spec'], how='left').merge(
        S[['mid', 'spec', 'adduct', 'mode', 'instrument', 'ingest_lib', 'prec', 'ce']], on=['mid', 'spec'], how='left')
    SP = SP.merge(C[['mid', 'pid', 'is_truth']], on=['mid', 'pid'], how='inner')
    os.makedirs(OUT, exist_ok=True)
    C.to_parquet(f'{OUT}/bench_hard.parquet', index=False)
    SP.to_parquet(f'{OUT}/bench_hard_spec.parquet', index=False)
    M.to_parquet(f'{OUT}/bench_hard_mols.parquet', index=False)
    S[S.mid.isin(good)].to_parquet(f'{OUT}/bench_hard_spectra.parquet', index=False)
    log('bench written: molecules', len(M), M.stratum.value_counts().to_dict(), '| candidate rows', len(C),
        '| spectrum rows', len(SP))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--procs', type=int, default=14)
    ap.add_argument('--n-tims', type=int, default=600)
    ap.add_argument('--stages', default='select,structures,neural,rr8,assemble')
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    os.makedirs(TMP, exist_ok=True)
    done = dict(select='mols.parquet', structures='struct.npz', neural='cands.parquet', rr8='rr_cand.parquet')
    for s in a.stages.split(','):
        if s in done and os.path.exists(f'{TMP}/{done[s]}') and not a.force:
            log('skip', s, '(cached)'); continue
        log('=== stage', s); globals()['stage_' + s](a)


if __name__ == '__main__':
    main()
