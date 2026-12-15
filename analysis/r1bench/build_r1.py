"""Clean RANK-1 BENCH (2026-10-28): held-out timsTOF molecules + same-formula PubChem rivals.

Molecules: enveda-180 (timsTOF, the hidden test's instrument) structures in the 10% molecular holdout of
sanpier/casmi-spectrum-model-v1 (molecules.parquet split == 'validation'), so best_validation_model.pt never saw
them. Candidates: the truth + N_RIVALS best-documented same-formula PubChem-tier structures (isobench picker,
analysis/isobench/build_bench.py: candidates). Kept only when the truth is in the PubChem tier (the hidden answers are
known natural products) and at least one rival exists. Up to MAX_SPEC spectra per molecule, [M+H]+ first.

Leak notes: our ft2 GLACIER saw 14,283 holdout structures (use stock GLACIER or a retrained clean ft2 on this bench);
the public pipeline's FPNet full1 / LightGBM boosters saw all of train (never score this bench with them).

python analysis/r1bench/build_r1.py [--n 3000] [--procs 7]   -> work/r1bench/bench.json
python analysis/r1bench/build_r1.py --mix                     -> work/r1bench/bench_mix.json

--mix (2026-10-28): bench.json put the truth below all 30 rivals on popularity in 92% of molecules (these holdout
molecules are rare in PubChem; the hidden answers are not), so popularity is not learnable here. bench_mix keeps the
truth + N_POP most popular + N_SIM most Tanimoto-similar same-formula structures (look-alikes, like real pipeline
rivals). Train the judge on spectrum signals only; tune the popularity weight on the real pipeline.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = r'C:/Users/adity/Downloads/Enveda'
sys.path.insert(0, f'{ROOT}/analysis/isobench')
import build_bench as bb   # noqa: E402  candidates(), _init(), ADDUCTS, MAX_SPEC

OUT = f'{ROOT}/work/r1bench'
SPLIT = f'{ROOT}/ext/sanpier__casmi-spectrum-model-v1/molecules.parquet'
N_POP, N_SIM = 15, 15


def cands_mix(job):
    """job = (key, truth_smiles, formula, mass) -> (key, [cand dicts]): truth + N_POP popular + N_SIM look-alikes."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    W = bb._W
    key, tsmi, form, mass = job
    m, off, smi = W['mass'], W['off'], W['smi']
    tol = mass * bb.PPM * 1e-6
    a = int(np.searchsorted(m, mass - tol, 'left')); b = int(np.searchsorted(m, mass + tol, 'right'))
    rows = np.arange(a, b)
    pop = np.log1p(np.asarray(W['ls'][a:b], np.float32)) + np.log1p(np.asarray(W['lp'][a:b], np.float32))
    if len(rows) > bb.MAX_PARSE:
        sel = np.argpartition(-pop, bb.MAX_PARSE - 1)[:bb.MAX_PARSE]
        rows, pop = rows[sel], pop[sel]
    o = np.argsort(-pop, kind='stable'); rows, pop = rows[o], pop[o]
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    tm = Chem.MolFromSmiles(tsmi)
    tfp = gen.GetFingerprint(tm) if tm is not None else None
    truth, pool, seen = None, [], set()
    for r, p in zip(rows, pop):
        k = bb._ik(W['ik'][r])
        if not k or k in seen:
            continue
        s = bytes(smi[off[r]:off[r + 1]]).decode('ascii', 'ignore')
        mm = Chem.MolFromSmiles(s)
        if mm is None or CalcMolFormula(mm) != form:
            continue
        seen.add(k)
        if k == key:
            truth = dict(smiles=s, key=k, pop=float(p), truth=True, sim=1.0, src='truth')
        else:
            sim = DataStructs.TanimotoSimilarity(tfp, gen.GetFingerprint(mm)) if tfp is not None else 0.0
            pool.append(dict(smiles=s, key=k, pop=float(p), truth=False, sim=float(sim)))
    if truth is None:
        return key, [dict(smiles=tsmi, key=key, pop=float('nan'), truth=True, sim=1.0, src='truth')]
    out, used = [truth], set()
    for c in pool[:N_POP]:                                          # pool is popularity-ordered
        out.append({**c, 'src': 'pop'}); used.add(c['key'])
    for c in sorted(pool, key=lambda c: -c['sim']):
        if sum(x['src'] == 'sim' for x in out) >= N_SIM:
            break
        if c['key'] not in used:
            out.append({**c, 'src': 'sim'}); used.add(c['key'])
    return key, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=3000)
    ap.add_argument('--procs', type=int, default=7)
    ap.add_argument('--mix', action='store_true')
    ap.add_argument('--np', action='store_true', help='natural-product holdout (COCONUT/LOTUS keys, any library but '
                    'enveda-180) -> bench_np.json; implies --mix. bench_mix holds 0 natural products, the hidden test is NPs')
    a = ap.parse_args()
    a.mix = a.mix or a.np
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt
    RDLogger.DisableLog('rdApp.*')
    mo = pd.read_parquet(SPLIT, columns=['key', 'split'])
    hold = set(mo.key[mo.split == 'validation'])
    cols = ['inchikey14', 'normalized_smiles', 'molecular_formula', 'adduct', 'ionization_mode', 'instrument_type',
            'precursor_mz', 'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities', 'num_peaks']
    if a.np:
        npk = set(pd.read_parquet(f'{ROOT}/ext/yangkuangou__coconut-2026-10-casmi26-keys/coconut_casmi26_keys.parquet',
                                  columns=['official_key14']).official_key14.astype(str))
        npk |= set(pd.read_parquet(f'{ROOT}/ext/lotus/lotus_ik14_counts.parquet').index.astype(str).str[:14])
        hold &= npk
        lib_f = ('ingest_lib', '!=', 'enveda-180')
    else:
        lib_f = ('ingest_lib', '=', 'enveda-180')
    t = pq.read_table(f'{ROOT}/data/train.parquet', columns=cols,
                      filters=[lib_f, ('adduct', 'in', bb.ADDUCTS), ('num_peaks', '>=', 5)]).to_pandas()
    t = t[t.inchikey14.isin(hold)]
    print('holdout enveda-180 spectra', len(t), 'structures', t.inchikey14.nunique(), f'{time.time() - t0:.0f}s', flush=True)
    keys = np.array(sorted(t.inchikey14.unique()), dtype=object)
    np.random.default_rng(0).shuffle(keys)
    g = {k: v for k, v in t.groupby('inchikey14', sort=False)}
    mols = []
    for k in keys[:int(a.n * 1.6)]:               # extra: some drop (truth not in tier, no rival)
        sp = g[k]
        smi, form = sp.normalized_smiles.iloc[0], sp.molecular_formula.iloc[0]
        mm = Chem.MolFromSmiles(smi)
        if mm is None or not isinstance(form, str):
            continue
        mass = ExactMolWt(mm)
        if not 157 <= mass <= 1159 or mm.GetNumHeavyAtoms() > 80:
            continue
        sp = sp.assign(_mh=(sp.adduct != '[M+H]+').astype(int)).sort_values(['_mh', 'num_peaks'], ascending=[True, False])
        spectra = [dict(mz=[float(x) for x in r.ms2_mzs], it=[float(x) for x in r.ms2_normalized_intensities],
                        prec=float(r.precursor_mz), adduct=r.adduct, mode=r.ionization_mode,
                        instrument=str(r.instrument_type), ce_ev=[float(x) for x in r.collision_energy_ev]
                        if r.collision_energy_ev is not None else [])
                   for r in sp.head(bb.MAX_SPEC).itertuples()]
        mols.append(dict(mid=f'r1:{k}', lib='np' if a.np else 'enveda-180', key=k, truth_smiles=smi, formula=form, mass=mass,
                         spectra=spectra))
    del t, g
    print('candidates for', len(mols), 'molecules', f'{time.time() - t0:.0f}s', flush=True)
    jobs = [(m['key'], m['truth_smiles'], m['formula'], m['mass']) for m in mols]
    with Pool(a.procs, initializer=bb._init) as P:
        res = dict(P.imap_unordered(cands_mix if a.mix else bb.candidates, jobs, chunksize=8))
    keep = []
    for m in mols:
        c = res[m['key']]
        tr = next(x for x in c if x['truth'])
        if np.isfinite(tr['pop']) and len(c) >= 2:
            m['cands'] = c
            keep.append(m)
        if len(keep) >= a.n:
            break
    json.dump(keep, open(f'{OUT}/bench_np.json' if a.np else f'{OUT}/bench_mix.json' if a.mix else f'{OUT}/bench.json', 'w'))
    nc = [len(m['cands']) for m in keep]
    print(f'kept {len(keep)} of {len(mols)} | cands mean {np.mean(nc):.1f} | spectra mean '
          f'{np.mean([len(m["spectra"]) for m in keep]):.1f} | done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
