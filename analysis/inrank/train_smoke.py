"""CPU smoke test for the TiFP spectrum->fingerprint scorer.

What it does, in order:
  1. reads a filtered slice of ``data/train.parquet`` (competition training spectra only),
  2. drops both contaminated libraries (``enveda-180`` = the decoy labels that sit on the 400 test
     spectra, and ``enveda-np-examples`` = the evaluation panel),
  3. builds one batch of (spectrum, Morgan fingerprint) pairs and mines K same-formula hard
     negatives per query,
  4. runs one forward + backward pass of :class:`tifp.TiFP` and prints the losses.

Run:  python analysis/inrank/train_smoke.py [--batch 16] [--neg 7]
Target runtime on a laptop CPU: ~30 s.
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

import tifp  # noqa: E402

# Provenance rule: no NIST library, ever. enveda-180 carries the same-formula decoy annotation on
# exactly the 1213 spectra that the visible test set duplicates, so it is not usable as a positive.
BANNED_LIBS = {'enveda-180', 'enveda-np-examples'}
ALLOWED_LIBS = ['pluskal_ms2', 'riken', 'gnps', 'massbank', 'mona', 'spectraverse',
                'msdial', 'drug_plus', 'masaryk']


def read_slice(train_path: str, n_rows: int, seed: int = 0) -> pd.DataFrame:
    """Filtered read: only allowed libraries, only the columns we need."""
    tbl = pq.read_table(
        train_path,
        filters=[('ingest_lib', 'in', ALLOWED_LIBS)],
        columns=['ingest_lib', 'inchikey14', 'molecular_formula', 'adduct', 'precursor_mz',
                 'ionization_mode', 'collision_energy_ev', 'ms2_mzs',
                 'ms2_normalized_intensities', 'normalized_smiles'],
    )
    df = tbl.to_pandas()
    assert not set(df.ingest_lib.unique()) & BANNED_LIBS
    if len(df) > n_rows:
        df = df.sample(n_rows, random_state=seed).reset_index(drop=True)
    return df


def structure_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per inchikey14: smiles, formula, exact mass, Morgan counts, element target."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512)

    st = df.drop_duplicates('inchikey14')[['inchikey14', 'normalized_smiles', 'molecular_formula']]
    rows = []
    for ik, smi, formula in st.itertuples(index=False):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        m = rdMolDescriptors.CalcMolFormula(mol)
        rows.append(dict(key=ik, formula=m, exact_mass=float(rdMolDescriptors.CalcExactMolWt(mol)),
                         fp=gen.GetFingerprintAsNumPy(mol).astype(np.float32)))
    out = pd.DataFrame(rows)
    out['elem'] = [tifp.element_target(f) for f in out.formula]
    return out


def build_batch(df: pd.DataFrame, st: pd.DataFrame, batch: int, k_neg: int, seed: int = 0):
    """One (spectra, true fp, K same-formula decoy fps) batch. Queries are drawn only from
    structures that have at least one same-formula sibling in the slice."""
    rng = random.Random(seed)
    np.random.seed(seed)

    sib = st.groupby('formula').key.apply(list)
    key2row = {k: i for i, k in enumerate(st.key)}
    have = set(df.inchikey14)
    usable = {k for ks in sib.values if len(ks) >= 2 for k in ks if k in have}
    if len(usable) < batch:
        raise SystemExit(f'not enough same-formula structures in the slice: {len(usable)}')

    sub = df[df.inchikey14.isin(usable)]
    pick = sub.sample(batch, random_state=seed)

    X = np.zeros((batch, 96, 4), np.float32)
    L = np.zeros(batch, np.int64)
    M = np.zeros((batch, 4), np.float32)
    A = np.zeros(batch, np.int64)
    P = np.zeros((batch, 512), np.float32)
    E = np.zeros((batch, len(tifp.ELEMENTS)), np.float32)
    N = np.zeros((batch, k_neg, 512), np.float32)
    n_formed = 0

    for b, row in enumerate(pick.itertuples(index=False)):
        x, ln = tifp.peaks(row.ms2_mzs, row.ms2_normalized_intensities, row.precursor_mz)
        X[b], L[b] = x, max(ln, 1)
        M[b] = tifp.metadata(row.precursor_mz, row.adduct, row.ionization_mode, row.collision_energy_ev)
        A[b] = tifp.adduct_id(row.adduct)
        r = key2row[row.inchikey14]
        P[b] = st.fp.iloc[r]
        E[b] = st.elem.iloc[r]
        siblings = [s for s in sib[st.formula.iloc[r]] if s != row.inchikey14]
        rng.shuffle(siblings)
        chosen = (siblings * (k_neg // max(len(siblings), 1) + 1))[:k_neg]
        for j, s in enumerate(chosen):
            N[b, j] = st.fp.iloc[key2row[s]]
        n_formed += len(chosen)

    import torch
    t = lambda a, dt: torch.as_tensor(a, dtype=dt)  # noqa: E731
    return dict(x=t(X, torch.float32), lengths=t(L, torch.int64), meta=t(M, torch.float32),
                adduct=t(A, torch.int64), fp=t(P, torch.float32), neg=t(N, torch.float32),
                elem=t(E, torch.float32), n_formed=n_formed)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', default=os.path.join(ROOT, 'data', 'train.parquet'))
    ap.add_argument('--rows', type=int, default=20000, help='rows of train.parquet to sample')
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--neg', type=int, default=7, help='same-formula hard negatives per query')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    import torch
    torch.manual_seed(args.seed)

    t0 = time.time()
    df = read_slice(args.train, args.rows, args.seed)
    st = structure_table(df)
    batch = build_batch(df, st, args.batch, args.neg, args.seed)
    print(f'data      : {len(df)} spectra / {len(st)} structures / '
          f'{df.ingest_lib.nunique()} libraries in {time.time() - t0:.1f}s')
    print(f'batch     : {args.batch} queries x (1 positive + {args.neg} same-formula negatives) '
          f'= {batch["n_formed"] + args.batch} fingerprints')
    print(f'peaks     : median valid peaks {int(np.median(batch["lengths"].numpy()))} '
          f'(max {int(batch["lengths"].max())})')

    cfg = dict(tifp.DEFAULT_CFG, fp_bits=512, width=128, layers=2, heads=4, embedding=128)
    model = tifp.TiFP(cfg)
    n_par = sum(p.numel() for p in model.parameters())
    print(f'model     : TiFP fp_bits={cfg["fp_bits"]} width={cfg["width"]} layers={cfg["layers"]} '
          f'-> {n_par / 1e6:.2f}M params')

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    model.train()
    t0 = time.time()
    out = model(batch['x'], batch['lengths'], batch['meta'], batch['adduct'], batch['fp'])
    loss, parts = tifp.ranking_loss(out, batch['fp'], batch['neg'], batch['elem'], cfg)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
    opt.step()
    dt = time.time() - t0

    print('forward+backward: %.2fs  grad_norm %.3f' % (dt, gnorm))
    print('losses    : ' + '  '.join(f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}'
                                     for k, v in parts.items()))
    assert np.isfinite(parts['total']), 'non-finite loss'
    print('OK        : one step completed, loss is finite')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
