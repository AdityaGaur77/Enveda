"""graft idea 3: parents WITHOUT spectra. The sanpier scorer is a two-tower model, so one spectrum embedding can be
compared with every pool structure at any mass. Parents = top-K pool structures by the model score within +-WIN Da of
the target mass (truth excluded). Reference: 'oracle' parents = top-K pool structures by Morgan Tanimoto to the truth
(the best any structure-space retrieval could do).

Outputs work/graft/parents_pool_nn.parquet, parents_pool_oracle.parquet in the genrank parents schema
(mid, prank, psmiles, pskey, modcos = retrieval score, tani_truth) -> analysis/graft/gen_graft.py --parents ...

fiora_venv python -I -X utf8 analysis/graft/pool_parents.py [--procs 10] [--k 20] [--win 300]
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

ROOT = 'C:/Users/adity/Downloads/Enveda'
OUT = f'{ROOT}/work/graft'
HB = f'{ROOT}/work/hardbench'
SAN = f'{ROOT}/ext/sanpier__casmi-spectrum-model-v1'
CHUNK = 25000


def _fp_chunk(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = np.zeros((len(smiles), 256), np.uint8)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        if m is not None:
            out[i] = np.packbits(gen.GetFingerprintAsNumPy(m).astype(np.uint8))
    return out


def load_model():
    import torch
    pk = types.ModuleType('_pp'); pk.__path__ = [SAN]; sys.modules['_pp'] = pk
    for n in ('features', 'model'):
        sp = importlib.util.spec_from_file_location('_pp.' + n, os.path.join(SAN, n + '.py'))
        m = importlib.util.module_from_spec(sp); sys.modules[sp.name] = m; sp.loader.exec_module(m)
    cfg = json.load(open(f'{SAN}/config.json'))
    net = sys.modules['_pp.model'].SpectrumCandidateModel(cfg)
    net.load_state_dict(torch.load(f'{SAN}/best_validation_model.pt', map_location='cpu', weights_only=True)['state_dict'])
    return sys.modules['_pp.features'], cfg, net.eval(), torch


def topk_merge(best_s, best_i, s, idx0, k):
    """best_s/best_i: [nq, k]; s: [nchunk, nq] scores (masked = -inf). Keep the top k per query."""
    kk = min(k, s.shape[0])
    part = np.argpartition(-s, kk - 1, axis=0)[:kk]                      # [kk, nq]
    ps = np.take_along_axis(s, part, 0)
    cs = np.concatenate([best_s, ps.T], 1); ci = np.concatenate([best_i, (part + idx0).T], 1)
    o = np.argsort(-cs, 1)[:, :k]
    return np.take_along_axis(cs, o, 1), np.take_along_axis(ci, o, 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--procs', type=int, default=10); ap.add_argument('--k', type=int, default=20)
    ap.add_argument('--win', type=float, default=300.0); ap.add_argument('--n', type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    P = pd.read_parquet(f'{ROOT}/ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet', columns=['key', 'smiles', 'mass'])
    pmass = P.mass.values.astype(np.float32); pkey = P.key.values; psm = P.smiles.values
    fpf = f'{OUT}/pool_morgan2048.npy'
    if os.path.exists(fpf):
        FP = np.load(fpf)
    else:
        ch = [list(psm[i:i + 5000]) for i in range(0, len(psm), 5000)]
        with Pool(a.procs) as pool:
            FP = np.concatenate(pool.map(_fp_chunk, ch))
        np.save(fpf, FP)
    print('pool fingerprints', FP.shape, f'{time.time() - t0:.0f}s', flush=True)
    feat, cfg, net, torch = load_model()
    torch.set_num_threads(a.procs)
    sys.path.insert(0, f'{ROOT}/analysis/rrk')
    from rrk_lib import SAN_ADDUCT
    M = pd.read_parquet(f'{HB}/bench_hard_mols.parquet'); M = M[M.stratum == 'np']
    if a.n:
        M = M.sample(n=a.n, random_state=0)
    S = pd.read_parquet(f'{HB}/bench_hard_spectra.parquet'); S = S[S.mid.isin(set(M.mid))]
    # ---- query vectors: mean spectrum embedding and mean predicted-fingerprint logits per molecule
    Zb, Pb, mids = [], [], []
    with torch.inference_mode():
        for mid, g in S.groupby('mid', sort=False):
            rec = []
            for r in g.itertuples():
                try:
                    pk, n = feat.peaks(np.asarray(r.mz, float), np.asarray(r.it, float), float(r.prec), cfg['max_peaks'])
                    if n < cfg['min_peaks']:
                        continue
                    ce = np.asarray(r.ce_ev if r.ce_ev is not None else [], float)
                    mt, ad = feat.metadata(float(r.prec), SAN_ADDUCT.get(str(r.adduct), str(r.adduct)), str(r.mode).lower(), ce)
                    rec.append((pk, n, mt, ad))
                except (ValueError, TypeError):
                    continue
            if not rec:
                continue
            Z, Pp = net.encode_spectra(torch.tensor(np.stack([x[0] for x in rec])), torch.tensor([x[1] for x in rec]),
                                       torch.tensor(np.stack([x[2] for x in rec])), torch.tensor([x[3] for x in rec]))
            Zb.append(Z.mean(0).numpy()); Pb.append(Pp.mean(0).numpy()); mids.append(mid)
    Zb = np.stack(Zb).astype(np.float32); Pb = np.stack(Pb).astype(np.float32)
    M = M.set_index('mid').loc[mids]
    nq = len(mids)
    target = M.target_mass.values.astype(np.float32); tpid = M.truth_pid.values; skey = M.sanpier_key.values
    TF = np.unpackbits(FP[tpid], axis=1).astype(np.float32); tcnt = TF.sum(1)
    print('queries', nq, f'{time.time() - t0:.0f}s', flush=True)
    k = a.k
    TAGS = ('nn', 'or', 'fp', 'near')
    bs = {t: np.full((nq, k), -np.inf, np.float32) for t in TAGS}
    bi = {t: np.zeros((nq, k), np.int64) for t in TAGS}
    Prob = 1.0 / (1.0 + np.exp(-Pb)); psum = Prob.sum(1)            # predicted fingerprint (bit probabilities)
    truth_keys = {}
    for q in range(nq):
        truth_keys.setdefault(pkey[tpid[q]], []).append(q); truth_keys.setdefault(skey[q], []).append(q)
    with torch.inference_mode():
        for c0 in range(0, len(P), CHUNK):
            c1 = min(c0 + CHUNK, len(P))
            F = np.unpackbits(FP[c0:c1], axis=1).astype(np.float32)
            E = net.encode_molecules(torch.tensor(F)).numpy()
            s_nn = (E @ Zb.T) / cfg['temperature'] + cfg['fp_score_weight'] * (F @ Pb.T) / cfg['fp_bits']
            inter = F @ TF.T
            s_or = inter / (F.sum(1, keepdims=True) + tcnt[None] - inter + 1e-9)
            bad = np.abs(pmass[c0:c1, None] - target[None]) > a.win
            for j in range(c0, c1):                               # the truth and its key copies are never parents
                for q in truth_keys.get(pkey[j], ()):
                    bad[j - c0, q] = True
            s_nn[bad] = -np.inf; s_or[bad] = -np.inf
            bs['nn'], bi['nn'] = topk_merge(bs['nn'], bi['nn'], s_nn, c0, k)
            bs['or'], bi['or'] = topk_merge(bs['or'], bi['or'], s_or, c0, k)
            # 'fp': soft Tanimoto between the predicted fingerprint and each pool fingerprint (substructure match,
            # less tied to the exact mass than the embedding score). 'near': same, but only parents within 60 Da.
            ip = F @ Prob.T
            s_fp = ip / (F.sum(1, keepdims=True) + psum[None] - ip + 1e-9)
            s_fp[bad] = -np.inf
            bs['fp'], bi['fp'] = topk_merge(bs['fp'], bi['fp'], s_fp, c0, k)
            s_fp[np.abs(pmass[c0:c1, None] - target[None]) > 60.0] = -np.inf
            bs['near'], bi['near'] = topk_merge(bs['near'], bi['near'], s_fp, c0, k)
            if (c0 // CHUNK) % 5 == 0:
                print(f'pool {c1}/{len(P)} {time.time() - t0:.0f}s', flush=True)
    for t, name in (('nn', 'parents_pool_nn'), ('or', 'parents_pool_oracle'), ('fp', 'parents_pool_fp'), ('near', 'parents_pool_fpnear')):
        rows = []
        for q in range(nq):
            for r in range(k):
                j = int(bi[t][q, r])
                if not np.isfinite(bs[t][q, r]):
                    continue
                pf = np.unpackbits(FP[j]).astype(np.float32); it = float((pf * TF[q]).sum())
                rows.append((mids[q], r + 1, psm[j], pkey[j], float(bs[t][q, r]), it / (pf.sum() + tcnt[q] - it + 1e-9),
                             float(pmass[j] - target[q])))
        R = pd.DataFrame(rows, columns=['mid', 'prank', 'psmiles', 'pskey', 'modcos', 'tani_truth', 'dmass'])
        R.to_parquet(f'{OUT}/{name}.parquet')
        out = []
        for kk in (1, 3, 6, 20):
            tm = R[R.prank <= kk].groupby('mid').tani_truth.max()
            out.append(f'k{kk}: median {tm.median():.2f} >=0.5 {(tm >= .5).mean():.2f} >=0.7 {(tm >= .7).mean():.2f}')
        print(name, '| best parent Tanimoto to truth |', ' | '.join(out), '| same-mass share', round((R.dmass.abs() < 0.01).mean(), 3))
    print('done', f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
