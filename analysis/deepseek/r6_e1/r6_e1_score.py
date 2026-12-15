"""R6-E1 stage 1: per-spectrum sanpier-v1 scores for the E1 adjudication bench.

Two benches, written under analysis/deepseek/r6_e1/:
  bench_mix  3000 enveda-180 timsTOF holdout molecules (sanpier best_validation_model is clean),
             candidates = truth + 15 popular + 15 look-alike same-formula, spectra <= 4 (all timsTOF).
  panel      250 enveda-np-examples timsTOF molecules (the hidden-test instrument AND class),
             query spectra = the benchmark's own 1,184 enveda-np-examples train rows,
             candidates = truth + every same-formula candidate of the panel's
             structure_in_pool_no_reference table whose structure resolves offline.
             Scored with BOTH checkpoints: best_validation_model (18/250 clean) and
             final_model (the checkpoint the deployed E1 uses; trained on 232/250 of these identities).

Math identical to analysis/r1bench/score_neural.py (the p464/p531 NEURAL cell), but per-spectrum:
    score[s, c] = cos[Z_s, M_c]/temperature + fp_score_weight * (P_s . F_c)/fp_bits
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

ROOT = r'C:/Users/adity/Downloads/Enveda'
B = f'{ROOT}/ext/sanpier__casmi-spectrum-model-v1'
OUT = f'{ROOT}/analysis/deepseek/r6_e1'
sys.path.insert(0, B)
from features import peaks, metadata, structure  # noqa: E402
from model import SpectrumCandidateModel  # noqa: E402

CFG = json.load(open(f'{B}/config.json'))


# ---------------------------------------------------------------- fingerprints
def _fp_worker(smiles):
    try:
        return smiles, np.asarray(structure(smiles, CFG['fp_bits'])[-1], np.float32)
    except Exception:
        return smiles, None


def fingerprints(smis, procs=12):
    smis = sorted(set(smis))
    t0 = time.time()
    with Pool(procs) as p:
        res = dict(p.map(_fp_worker, smis, chunksize=64))
    ok = {k: v for k, v in res.items() if v is not None}
    print(f'fingerprints {len(ok)}/{len(smis)} in {time.time()-t0:.0f}s', flush=True)
    return ok


# ---------------------------------------------------------------- bench loaders
def load_bench_mix():
    bench = json.load(open(f'{ROOT}/work/r1bench/bench_mix.json'))
    gl = json.load(open(f'{ROOT}/work/r1bench/scores_glacier_stock_bench_mix.json'))
    mols = []
    for m in bench:
        spectra, conds = [], []
        for s in m['spectra']:
            spectra.append((s['mz'], s['it'], s['prec'], s['adduct'], s['mode'], s['ce_ev']))
            conds.append((s['mode'], s['adduct'], tuple(s['ce_ev'])))
        cands = [dict(key=c['key'], smiles=c['smiles'], truth=bool(c['truth']),
                      pop=float(c['pop']) if np.isfinite(c['pop']) else np.nan,
                      gl=float(gl.get(m['mid'], {}).get(c['smiles'], np.nan))) for c in m['cands']]
        mols.append(dict(bench='bench_mix', mid=m['mid'], key=m['key'], truth_smiles=m['truth_smiles'],
                         spectra=spectra, conds=conds, cands=cands))
    return mols


def load_bench_npc():
    bench = json.load(open(f'{ROOT}/work/r1bench/bench_npc.json'))
    gl = json.load(open(f'{ROOT}/work/r1bench/scores_glacier_stock_bench_npc.json'))
    mols = []
    for m in bench:
        spectra, conds = [], []
        for s in m['spectra']:
            spectra.append((s['mz'], s['it'], s['prec'], s['adduct'], s['mode'], s['ce_ev']))
            conds.append((s['mode'], s['adduct'], tuple(s['ce_ev'])))
        cands = [dict(key=c['key'], smiles=c['smiles'], truth=bool(c['truth']),
                      pop=float(c['pop']) if np.isfinite(c['pop']) else np.nan,
                      gl=float(gl.get(m['mid'], {}).get(c['smiles'], np.nan))) for c in m['cands']]
        mols.append(dict(bench='bench_mix', mid=m['mid'], key=m['key'], truth_smiles=m['truth_smiles'],
                         spectra=spectra, conds=conds, cands=cands))
    return mols


def load_panel():
    import pyarrow.parquet as pq
    spec = pq.read_table(f'{ROOT}/data/train.parquet',
                         columns=['inchikey14', 'adduct', 'ionization_mode', 'precursor_mz',
                                  'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities'],
                         filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas()
    mc = pd.read_parquet(f'{ROOT}/ext/dmitriigluzdov__casmi26-natural-product-panel-benchmark/main_candidates.parquet')
    st = pd.read_parquet(f'{ROOT}/analysis/formula_eval/cache/panel_structures.parquet')
    k2s = dict(zip(st.key.astype(str), st.smiles))
    panel = pd.read_parquet(f'{ROOT}/ext/dmitriigluzdov__casmi26-natural-product-panel-benchmark/panel.parquet')
    mo = pd.read_parquet(f'{ROOT}/ext/sanpier__casmi-spectrum-model-v1/molecules.parquet')
    split = dict(zip(mo.key, mo.split))
    nos = mc[mc.scenario == 'structure_in_pool_no_reference'].copy()
    nos['candidate_key'] = nos.candidate_key.astype(str)
    truth_f = nos[nos.is_truth.astype(bool)].set_index('molecule').formula.to_dict()
    mols = []
    for mid in panel.molecule.astype(str):
        g = spec[spec.inchikey14 == mid]
        if not len(g):
            continue
        spectra, conds = [], []
        for r in g.itertuples(index=False):
            ce = list(r.collision_energy_ev) if r.collision_energy_ev is not None else []
            spectra.append((list(r.ms2_mzs), list(r.ms2_normalized_intensities), float(r.precursor_mz),
                            r.adduct, r.ionization_mode, ce))
            conds.append((r.ionization_mode, r.adduct, tuple(ce)))
        tf = truth_f.get(mid)
        gg = nos[(nos.molecule == mid) & (nos.formula == tf)].drop_duplicates('candidate_key', keep='first')
        cands = []
        for key, is_t in zip(gg.candidate_key, gg.is_truth.astype(bool)):
            smi = k2s.get(key)
            if smi is None:
                continue
            cands.append(dict(key=key, smiles=smi, truth=bool(is_t), pop=np.nan, gl=np.nan))
        if not any(c['truth'] for c in cands) or len(cands) < 2:
            continue
        mols.append(dict(bench='panel', mid=f'panel:{mid}', key=mid, truth_smiles=next(c['smiles'] for c in cands if c['truth']),
                         spectra=spectra, conds=conds, cands=cands, split=split.get(mid, '?')))
    return mols


# ---------------------------------------------------------------- scoring
@torch.inference_mode()
def score_bench(mols, ckpt, tag):
    t0 = time.time()
    net = SpectrumCandidateModel(CFG)
    net.load_state_dict(torch.load(f'{B}/{ckpt}', map_location='cpu', weights_only=True)['state_dict'])
    net.eval()
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))

    fps = fingerprints([c['smiles'] for m in mols for c in m['cands']])
    smi_list = sorted(fps)
    smi_idx = {s: i for i, s in enumerate(smi_list)}
    Fm = torch.tensor(np.stack([fps[s] for s in smi_list]))
    M = torch.cat([net.encode_molecules(Fm[i:i + 512]) for i in range(0, len(Fm), 512)])

    all_spec, spec_owner = [], []   # spec_owner: (mol_i, local_spec_j)
    for i, m in enumerate(mols):
        for j, (mzs, its, prec, adduct, mode, ce) in enumerate(m['spectra']):
            try:
                pk, n = peaks(mzs, its, prec, CFG['max_peaks'])
                if n < CFG['min_peaks']:
                    continue
                mt, ad = metadata(prec, adduct, mode, ce)
            except (ValueError, TypeError):
                continue
            all_spec.append((pk, n, mt, ad))
            spec_owner.append((i, j))
    print(f'{tag}: {len(all_spec)} usable spectra of {sum(len(m["spectra"]) for m in mols)}', flush=True)
    Zs, Ps = [], []
    for s in range(0, len(all_spec), 96):
        b = all_spec[s:s + 96]
        Z, P = net.encode_spectra(torch.tensor(np.stack([r[0] for r in b])),
                                  torch.tensor([r[1] for r in b]),
                                  torch.tensor(np.stack([r[2] for r in b])),
                                  torch.tensor([r[3] for r in b]))
        Zs.append(Z)
        Ps.append(P)
    Z = torch.cat(Zs)
    P = torch.cat(Ps)

    out_mols = []
    by_mol = {}
    for k, (i, j) in enumerate(spec_owner):
        by_mol.setdefault(i, []).append((k, j))
    for i, m in enumerate(mols):
        rows = by_mol.get(i, [])
        cands = [c for c in m['cands'] if c['smiles'] in fps]
        if len(rows) == 0 or len(cands) < 2 or not any(c['truth'] for c in cands):
            continue
        ci = [smi_idx[c['smiles']] for c in cands]
        Fc = Fm[ci]
        Mc = M[ci]
        ks = [k for k, _ in rows]
        z = Z[ks]
        p = P[ks]
        sc = (z @ Mc.T).numpy() / CFG['temperature'] + CFG['fp_score_weight'] * (p @ Fc.T).numpy() / CFG['fp_bits']
        assert np.isfinite(sc).all()
        out_mols.append(dict(
            bench=m['bench'], mid=m['mid'], key=m['key'], split=m.get('split', 'bench_mix'),
            conds=[m['conds'][j] for _, j in rows],
            n_spec_total=len(m['spectra']),
            cands=[dict(key=c['key'], smiles=c['smiles'], truth=c['truth'],
                        pop=c['pop'], gl=c['gl']) for c in cands],
            scores=sc.astype(np.float32),
        ))
    with open(f'{OUT}/scores_{tag}.pkl', 'wb') as fh:
        import pickle
        pickle.dump(out_mols, fh, protocol=4)
    print(f'{tag}: saved {len(out_mols)} molecules, {time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if which in ('all', 'bench_mix'):
        score_bench(load_bench_mix(), 'best_validation_model.pt', 'bench_mix_bv')
    if which in ('all', 'bench_npc'):
        score_bench(load_bench_npc(), 'best_validation_model.pt', 'bench_npc_bv')
    if which in ('all', 'panel'):
        mols = load_panel()
        score_bench(mols, 'best_validation_model.pt', 'panel_bv')
        score_bench(mols, 'final_model.pt', 'panel_final')
