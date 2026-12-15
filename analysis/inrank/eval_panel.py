"""Panel evaluation for a TiFP checkpoint under the three masks lib / nospec / dbdrop.

Protocol taken from the only offline split that has tracked the public board,
``ext/dmitriigluzdov__casmi26-natural-product-panel-benchmark``:

  250 ``enveda-np-examples`` structures, 1,184 timsTOF spectra, merged per (structure, polarity)
  -> 380 queries. Every query is ranked against the structures inside +-10 ppm of its measured
  neutral mass. Metric: MRR@25 and top-1, as in the benchmark's replay scripts. (The published
  0.581/0.589 uses 499 queries because it groups by adduct instead of polarity; see plan.md §4.)

The masks:
  lib     candidates = the pool window including the truth, and the query's own reference spectrum
          is still in the library, so a library-cosine term is available. This is the leaky number
          every previous offline benchmark reported, and the reason "offline gain did not transfer".
  nospec  the same window, fingerprint channel only: no reference spectrum is ever consulted.
          PRIMARY accept/reject metric.
  dbdrop  the truth is removed from the training-derived pool, so it can only be reached through
          an external structure table (LOTUS, CC0). Coverage is reported: not every panel molecule
          exists in LOTUS, and where it does not, no model can win.

Usage
  python eval_panel.py --build-cache                 # one off, ~2-3 min
  python eval_panel.py --ckpt <weights.pt> [--masks nospec,dbdrop]
  python eval_panel.py --stub                        # random weights, no checkpoint needed

Importable:  from eval_panel import evaluate;  evaluate(stub=True)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

import tifp  # noqa: E402

PANEL_DIR = os.path.join(ROOT, 'ext', 'dmitriigluzdov__casmi26-natural-product-panel-benchmark')
TRAIN = os.path.join(ROOT, 'data', 'train.parquet')
LOTUS = os.path.join(os.environ.get('LOCALAPPDATA', ''), 'Temp', 'opencode', 'ds_lotus',
                     'natural_products.parquet')
CACHE = os.path.join(HERE, 'cache')
PPM = 10.0
LIB_W = 5.0
ALLOWED_LIBS = ['pluskal_ms2', 'riken', 'gnps', 'massbank', 'mona', 'spectraverse',
                'msdial', 'drug_plus', 'masaryk', 'enveda-np-examples']

_MONO = dict(C=12.0, H=1.00782503207, N=14.0030740048, O=15.9949146196, P=30.97376163,
             S=31.97207100, F=18.99840322, Cl=34.96885268, Br=78.9183371, I=126.904473,
             Na=22.9897692809, K=38.96370668, Si=27.9769265325, B=11.0093054, Se=79.9165213)


# ------------------------------------------------------------------ chemistry helpers
def _rd():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    return Chem, rdMolDescriptors, rdFingerprintGenerator, rdMolStandardize


def formula_mass(formula: str) -> float:
    counts = tifp.parse_formula(formula)
    if not counts or any(e not in _MONO for e in counts):
        return float('nan')
    return float(sum(_MONO[e] * n for e, n in counts.items()))


_MOL = {}


def morgan(smiles: str) -> np.ndarray:
    """Morgan r=2, 2048 bits, cached."""
    if smiles in _MOL:
        return _MOL[smiles]
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        v = np.zeros(2048, np.float32)
    else:
        v = rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=2048).GetFingerprintAsNumPy(mol).astype(np.float32)
    _MOL[smiles] = v
    return v


def scorer_keys(smiles_iter):
    Chem, _, _, rdMS = _rd()
    taut = rdMS.TautomerEnumerator()
    out = []
    for s in smiles_iter:
        try:
            mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
            out.append(Chem.MolToInchiKey(taut.Canonicalize(mol))[:14] if mol is not None else '')
        except Exception:
            out.append('')
    return out


# ------------------------------------------------------------------ cache
def build_cache(verbose: bool = True) -> None:
    """cache/pool.parquet: every structure inside some panel window, with in_train / in_lotus."""
    os.makedirs(CACHE, exist_ok=True)
    t0 = time.time()
    panel = pd.read_parquet(os.path.join(PANEL_DIR, 'panel.parquet'),
                            columns=['molecule', 'measured_neutral_mass'])
    import pyarrow.parquet as pq
    _, rdMD, _, _ = _rd()

    tr = pq.read_table(TRAIN, columns=['ingest_lib', 'inchikey14', 'molecular_formula',
                                       'normalized_smiles']).to_pandas()
    tr = tr.drop_duplicates('inchikey14')
    tr['exact_mass'] = [formula_mass(f) for f in tr.molecular_formula]
    tr = tr[np.isfinite(tr.exact_mass)]
    train_keys = set(tr.inchikey14)
    tr = tr.rename(columns={'inchikey14': 'raw_key', 'normalized_smiles': 'smiles'})
    tr = tr[['raw_key', 'smiles', 'exact_mass']]

    lot = pd.read_parquet(LOTUS)[['ik14', 'smiles']].rename(columns={'ik14': 'raw_key'})
    from rdkit import Chem
    lot['exact_mass'] = [float(rdMD.CalcExactMolWt(m)) if (m := Chem.MolFromSmiles(s)) is not None
                         else np.nan for s in lot.smiles]
    lot = lot[np.isfinite(lot.exact_mass)][['raw_key', 'smiles', 'exact_mass']]
    lotus_keys = set(lot.raw_key)

    pool = pd.concat([tr, lot], ignore_index=True).drop_duplicates('raw_key')
    pool = pool.sort_values('exact_mass').reset_index(drop=True)
    if verbose:
        print(f'[cache] {len(pool)} distinct structures ({len(train_keys)} train / '
              f'{len(lotus_keys)} lotus) in {time.time() - t0:.0f}s')

    mv = pool.exact_mass.values
    keep = np.zeros(len(pool), bool)
    for m in panel.measured_neutral_mass.values:
        tol = m * PPM * 1e-6
        keep[np.searchsorted(mv, m - tol, 'left'):np.searchsorted(mv, m + tol, 'right')] = True
    pool = pool[keep].reset_index(drop=True)
    if verbose:
        print(f'[cache] {len(pool)} of them fall inside a panel window; scoring keys...')

    pool['scorer_key'] = scorer_keys(pool.smiles)
    pool = pool[pool.scorer_key != '']
    pool['in_train'] = pool.raw_key.isin(train_keys)
    pool['in_lotus'] = pool.raw_key.isin(lotus_keys)
    # merge duplicate metric identities, keeping the union of provenance
    agg = pool.groupby('scorer_key', observed=True).agg(
        smiles=('smiles', 'first'), exact_mass=('exact_mass', 'first'),
        raw_key=('raw_key', 'first'),
        in_train=('in_train', 'any'), in_lotus=('in_lotus', 'any')).reset_index()
    # searchsorted needs a mass-ordered table: groupby sorts by key, not by mass
    agg = agg.sort_values('exact_mass').reset_index(drop=True)
    agg.to_parquet(os.path.join(CACHE, 'pool.parquet'), index=False)
    if verbose:
        print(f'[cache] wrote {len(agg)} metric identities -> cache/pool.parquet '
              f'({time.time() - t0:.0f}s total)')


# ------------------------------------------------------------------ queries
def panel_queries():
    """499 (structure, polarity) queries from the enveda-np-examples spectra, merged per polarity."""
    import pyarrow.parquet as pq
    q = pq.read_table(TRAIN, filters=[('ingest_lib', '=', 'enveda-np-examples')],
                      columns=['normalized_smiles', 'adduct', 'precursor_mz', 'ionization_mode',
                               'collision_energy_ev', 'ms2_mzs',
                               'ms2_normalized_intensities']).to_pandas()
    q['scorer_key'] = scorer_keys(q.normalized_smiles)
    out = []
    for (k, mode), g in q.groupby(['scorer_key', 'ionization_mode'], observed=True):
        if not k:
            continue
        mz, it = merge_peak_lists(zip(g.ms2_mzs, g.ms2_normalized_intensities))
        if not len(mz):
            continue
        ce = pd.to_numeric(g.collision_energy_ev, errors='coerce').dropna().values
        out.append(dict(scorer_key=k, mode=mode, mz=mz, it=it,
                        precursor_mz=float(np.median(g.precursor_mz.values)),
                        adduct=str(g.adduct.mode().iloc[0]),
                        ce=float(ce.mean()) if len(ce) else np.nan))
    return out


def merge_peak_lists(pairs, tol=0.005, max_peaks=160):
    mzs, its = [], []
    for a, b in pairs:
        mz, it = tifp.array_value(a).astype(np.float64), tifp.array_value(b).astype(np.float64)
        if len(mz) and len(mz) == len(it) and it.max() > 0:
            mzs.append(mz); its.append(it / it.max())
    if not mzs:
        return np.zeros(0), np.zeros(0)
    mz = np.concatenate(mzs); it = np.concatenate(its)
    o = np.argsort(mz); mz, it = mz[o], it[o]
    keep, last = np.ones(len(mz), bool), 0
    for j in range(1, len(mz)):
        if mz[j] - mz[last] < tol:
            if it[j] >= it[last]:
                keep[last] = False; last = j
            else:
                keep[j] = False
        else:
            last = j
    mz, it = mz[keep], it[keep]
    if len(mz) > max_peaks:
        top = np.argsort(-it)[:max_peaks]; top.sort()
        mz, it = mz[top], it[top]
    return mz.astype(np.float32), it.astype(np.float32)


# ------------------------------------------------------------------ scoring
def score_fp(model, queries, cand_fp, batch=64):
    """(n_queries, n_cand) fingerprint-channel scores: f . z / sqrt(nbits)."""
    import torch
    out = np.zeros((len(queries), len(cand_fp)), np.float32)
    for s in range(0, len(queries), batch):
        chunk = queries[s:s + batch]
        X = np.zeros((len(chunk), 96, 4), np.float32)
        L = np.zeros(len(chunk), np.int64)
        M = np.zeros((len(chunk), 4), np.float32)
        A = np.zeros(len(chunk), np.int64)
        for b, q in enumerate(chunk):
            pk, ln = tifp.peaks(q['mz'], q['it'], q['precursor_mz'])
            X[b], L[b] = pk, max(ln, 1)
            M[b] = tifp.metadata(q['precursor_mz'], q['adduct'], q['mode'], q['ce'])
            A[b] = tifp.adduct_id(q['adduct'])
        with torch.no_grad():
            z = model.encode_spectra(torch.as_tensor(X), torch.as_tensor(L),
                                     torch.as_tensor(M), torch.as_tensor(A))['fp'].numpy()
        nb = min(z.shape[1], cand_fp.shape[1])
        out[s:s + len(chunk)] = (z[:, :nb] @ cand_fp[:, :nb].T) / np.sqrt(nb)
    return out


def cosine(a_mz, a_it, b_mz, b_it, tol=0.005):
    if not len(a_mz) or not len(b_mz):
        return 0.0
    pa = np.sqrt(a_it / a_it.sum()); pb = np.sqrt(b_it / b_it.sum())
    i = j = 0
    dot = 0.0
    while i < len(a_mz) and j < len(b_mz):
        t = max(tol, a_mz[i] * 10e-6)
        d = a_mz[i] - b_mz[j]
        if d < -t:
            i += 1
        elif d > t:
            j += 1
        else:
            dot += pa[i] * pb[j]; i += 1; j += 1
    return float(dot)


_SPEC: dict = {}


def library_spectra(raw_keys) -> dict:
    """raw inchikey14 -> [(mz, it)] reference spectra, for the ``lib`` mask only.

    This is the LEAKY mask: it asks "could a library cosine have found this?", so a candidate's own
    reference spectrum counts. Cheap implementation: read only the train rows whose stored
    ``inchikey14`` is one of the candidate raw keys (a parquet filter, no RDKit pass over 1.4 M rows).
    """
    key = svc_keyset(raw_keys)
    if key in _SPEC:
        return _SPEC[key]
    import pyarrow.parquet as pq
    q = pq.read_table(TRAIN,
                      filters=[('ingest_lib', 'in', ALLOWED_LIBS),
                               ('inchikey14', 'in', list(raw_keys))],
                      columns=['inchikey14', 'ms2_mzs',
                               'ms2_normalized_intensities']).to_pandas()
    idx: dict = {}
    for k, a, b in zip(q.inchikey14.values, q.ms2_mzs.values,
                       q.ms2_normalized_intensities.values):
        mz, it = tifp.array_value(a).astype(np.float64), tifp.array_value(b).astype(np.float64)
        if len(mz) and len(mz) == len(it) and it.max() > 0:
            idx.setdefault(k, []).append((mz, it / it.max()))
    _SPEC[key] = idx
    return idx


def svc_keyset(raw_keys):
    import hashlib
    return hashlib.sha1(('|'.join(sorted(map(str, raw_keys)))).encode()).hexdigest()[:16]


def evaluate(ckpt=None, stub=False, masks=('lib', 'nospec', 'dbdrop'), limit=None, verbose=True,
             pool=None):
    """Score the panel under the requested masks; returns {mask: metrics}."""
    import torch
    torch.manual_seed(0)
    if pool is None:
        p = os.path.join(CACHE, 'pool.parquet')
        if not os.path.exists(p):
            build_cache(verbose)
        pool = pd.read_parquet(p)
    # mass-ordered: every window lookup below is a searchsorted over exact_mass
    pool = pool.sort_values('exact_mass').reset_index(drop=True)
    panel = pd.read_parquet(os.path.join(PANEL_DIR, 'panel.parquet'),
                            columns=['molecule', 'measured_neutral_mass'])
    truth_mass = dict(zip(panel.molecule, panel.measured_neutral_mass))
    queries = panel_queries()
    queries = [q for q in queries if q['scorer_key'] in truth_mass]
    if limit:
        queries = queries[:limit]
    if verbose:
        print(f'pool      : {len(pool)} identities (in_train {int(pool.in_train.sum())}, '
              f'in_lotus {int(pool.in_lotus.sum())})')
        print(f'queries   : {len(queries)} (structure, polarity) from enveda-np-examples')

    model = tifp.load_checkpoint(None if stub else ckpt, strict=False)
    if verbose:
        miss = getattr(model, 'missing_keys', [])
        src = 'random-weight stub' if stub else str(ckpt)
        print(f'model     : {src} ({sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params'
              + (f'; {len(miss)} tensor(s) not filled by the checkpoint' if miss else ')'))

    lib_pool = library_spectra(pool.raw_key.values) if 'lib' in masks else {}
    mv = pool.exact_mass.values
    res = {m: dict(rr=[], win=[], unreachable=0) for m in masks}

    for qi, q in enumerate(queries):
        m = float(truth_mass[q['scorer_key']])
        tol = m * PPM * 1e-6
        lo, hi = np.searchsorted(mv, m - tol, 'left'), np.searchsorted(mv, m + tol, 'right')
        win = pool.iloc[lo:hi]
        if not len(win):
            for mask in masks:
                res[mask]['rr'].append(0.0); res[mask]['win'].append(0)
            continue
        fp_all = np.stack([morgan(s) for s in win.smiles]).astype(np.float32)

        for mask in masks:
            sel = win.in_lotus.values if mask == 'dbdrop' else np.ones(len(win), bool)
            sub, subfp = win[sel], fp_all[sel]
            truth = np.flatnonzero(sub.scorer_key.values == q['scorer_key'])
            if not len(truth):
                res[mask]['rr'].append(0.0); res[mask]['win'].append(len(sub))
                res[mask]['unreachable'] += 1
                continue
            s = score_fp(model, [q], subfp)[0].astype(np.float64)
            if mask == 'lib':
                cos = np.array([max([cosine(q['mz'], q['it'], a, b)
                                     for a, b in lib_pool.get(k, [])] or [0.0])
                                for k in sub.raw_key.values])
                s = (s - s.mean()) / (s.std() + 1e-9) + LIB_W * cos
            order = np.argsort(-s, kind='stable')
            pos = np.flatnonzero(order == truth[0])
            rank = int(pos[0]) + 1 if len(pos) else 10 ** 9
            res[mask]['rr'].append(1.0 / rank if rank <= 25 else 0.0)
            res[mask]['win'].append(len(sub))
        if verbose and (qi + 1) % 100 == 0:
            print(f'  ... {qi + 1}/{len(queries)} queries')

    out = {}
    for mask, r in res.items():
        rr = np.array(r['rr'], dtype=np.float64)
        n = len(rr)
        out[mask] = dict(n=n,
                         mrr25=float(rr.mean()) if n else 0.0,
                         top1=float((rr == 1.0).mean()) if n else 0.0,
                         hit25=float((rr > 0).mean()) if n else 0.0,
                         median_window=float(np.median(r['win'])) if r['win'] else 0.0,
                         unreachable=int(r['unreachable']),
                         coverage=float(1 - r['unreachable'] / n) if n else 0.0)
    return out


def verdict(res):
    """Apply the pre-registered accept/reject rule (fixed before any GPU hour was spent)."""
    n = res.get('nospec', {})
    d = res.get('dbdrop', {})
    ok = (n.get('mrr25', 0) >= 0.640 and n.get('top1', 0) >= 0.470
          and d.get('mrr25', 0) >= 0.760)
    return dict(accept=bool(ok), nospec=n, dbdrop=d)


# ------------------------------------------------------------------ cli
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='')
    ap.add_argument('--stub', action='store_true')
    ap.add_argument('--masks', default='lib,nospec,dbdrop')
    ap.add_argument('--build-cache', action='store_true')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--json', default='')
    args = ap.parse_args(argv)

    if args.build_cache:
        build_cache()
        return 0
    masks = tuple(x.strip() for x in args.masks.split(',') if x.strip())
    if not args.stub and not args.ckpt:
        ap.error('give --ckpt PATH or --stub')
    res = evaluate(ckpt=args.ckpt or None, stub=args.stub, masks=masks,
                   limit=args.limit or None)
    print()
    print(f'{"mask":<8} {"MRR@25":>8} {"top1":>7} {"hit25":>7} {"n":>5} {"win":>6} {"cov":>6}')
    for k, v in res.items():
        print(f'{k:<8} {v["mrr25"]:>8.4f} {v["top1"]:>7.3f} {v["hit25"]:>7.3f} '
              f'{v["n"]:>5d} {v["median_window"]:>6.0f} {v["coverage"]:>6.3f}')
    print()
    print('reference: public FPNet A / A+B, nospec pool window, 499 queries at (identity, adduct) ->')
    print('           MRR@25 0.581 / 0.589, top-1 0.421 / 0.429. This script uses (identity, polarity)')
    print('           = 380 queries / median window 33, so treat that as a band, not a like-for-like.')
    print('accept   : nospec MRR@25 >= 0.640 and nospec top-1 >= 0.470 and dbdrop MRR@25 >= 0.760')
    print('verdict  :', verdict(res))
    if args.json:
        json.dump(dict(results=res, verdict=verdict(res)), open(args.json, 'w'), indent=1)
        print('wrote', args.json)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
