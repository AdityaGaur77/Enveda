"""Multi-library same-formula ISOMER BENCH (2026-10-24), after the forum method (Udam Liyanage, "Lessons from ~30
submissions"): a change must hold on held-out panels from several libraries before it is worth a leaderboard slot.

Per library (gnps, riken, mona, msdial, massbank, enveda-np-examples): N structures (seeded sample, distinct across
libraries, 157-1159 Da, >= 5 peaks, one of the 10 test adducts), up to 4 of their spectra ([M+H]+ first).
Candidates = the truth + the N_RIVALS best-documented PubChem-tier structures with EXACTLY the truth's formula
(popularity = log1p(SID) + log1p(PMID); no trained model, so no scorer can leak through the rival choice), deduplicated
by InChIKey first block.

python analysis/isobench/build_bench.py [--n 250] [--procs 7]   -> work/isobench/bench.json
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = r'C:/Users/adity/Downloads/Enveda'
PCT = f'{ROOT}/ext/ahmedberatozer__casmi26-pubchem-tier'
POP = f'{ROOT}/ext/dmitriigluzdov__casmi26-pubchem-popularity-prior'
OUT = f'{ROOT}/work/isobench'
LIBS = ['gnps', 'riken', 'mona', 'msdial', 'massbank', 'enveda-np-examples']
ADDUCTS = ['[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+', '[M-H]-', '[M-H2O-H]-',
           '[M+CH2O2-H]-', '[M+Cl]-']
PPM, N_RIVALS, MAX_PARSE, MAX_SPEC = 2.0, 30, 4000, 4
_W = {}


def _init():
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    _W['mass'] = np.load(f'{PCT}/pc_mass.npy', mmap_mode='r')
    _W['off'] = np.load(f'{PCT}/pc_off.npy', mmap_mode='r')
    _W['smi'] = np.load(f'{PCT}/pc_smiles.npy', mmap_mode='r')
    _W['ik'] = np.load(f'{POP}/pc_ik14.npy', mmap_mode='r')
    _W['ls'] = np.load(f'{POP}/pc_lsid.npy', mmap_mode='r')
    _W['lp'] = np.load(f'{POP}/pc_lpmid.npy', mmap_mode='r')


def _ik(x):
    return x.decode('ascii', 'ignore') if isinstance(x, (bytes, np.bytes_)) else str(x)


def candidates(job):
    """job = (key, truth_smiles, formula, mass) -> (key, [cand dicts]) ; truth first-block key = key."""
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    key, tsmi, form, mass = job
    m, off, smi = _W['mass'], _W['off'], _W['smi']
    tol = mass * PPM * 1e-6
    a = int(np.searchsorted(m, mass - tol, 'left')); b = int(np.searchsorted(m, mass + tol, 'right'))
    rows = np.arange(a, b)
    pop = np.log1p(np.asarray(_W['ls'][a:b], np.float32)) + np.log1p(np.asarray(_W['lp'][a:b], np.float32))
    if len(rows) > MAX_PARSE:
        sel = np.argpartition(-pop, MAX_PARSE - 1)[:MAX_PARSE]
        rows, pop = rows[sel], pop[sel]
    o = np.argsort(-pop, kind='stable'); rows, pop = rows[o], pop[o]
    out, seen = [], set()
    for r, p in zip(rows, pop):
        k = _ik(_W['ik'][r])
        if not k or k in seen:
            continue
        s = bytes(smi[off[r]:off[r + 1]]).decode('ascii', 'ignore')
        mm = Chem.MolFromSmiles(s)
        if mm is None or CalcMolFormula(mm) != form:
            continue
        seen.add(k)
        if k == key:
            out.append(dict(smiles=s, key=k, pop=float(p), truth=True))
        elif sum(not c['truth'] for c in out) < N_RIVALS:
            out.append(dict(smiles=s, key=k, pop=float(p), truth=False))
        if sum(not c['truth'] for c in out) >= N_RIVALS and any(c['truth'] for c in out):
            break
    if not any(c['truth'] for c in out):
        out.append(dict(smiles=tsmi, key=key, pop=float('nan'), truth=True))   # truth not in the tier
    return key, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=250)
    ap.add_argument('--procs', type=int, default=7)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt
    RDLogger.DisableLog('rdApp.*')
    cols = ['ingest_lib', 'inchikey14', 'normalized_smiles', 'molecular_formula', 'adduct', 'ionization_mode',
            'instrument_type', 'precursor_mz', 'collision_energy_ev', 'collision_energy_orig',
            'collision_energy_orig_units', 'ms2_mzs', 'ms2_normalized_intensities', 'num_peaks']
    t = pq.read_table(f'{ROOT}/data/train.parquet', columns=cols,
                      filters=[('ingest_lib', 'in', LIBS), ('adduct', 'in', ADDUCTS), ('num_peaks', '>=', 5)]).to_pandas()
    print('spectra', len(t), t.ingest_lib.value_counts().to_dict(), f'{time.time() - t0:.0f}s', flush=True)
    rng = np.random.default_rng(0)
    used, mols = set(), []
    for lib in LIBS:
        g = t[t.ingest_lib == lib]
        keys = np.array(sorted(g.inchikey14.unique()), dtype=object); rng.shuffle(keys)
        n = 0
        for k in keys:
            if n >= a.n or k in used:
                continue
            sp = g[g.inchikey14 == k]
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
                       for r in sp.head(MAX_SPEC).itertuples()]
            mols.append(dict(mid=f'{lib}:{k}', lib=lib, key=k, truth_smiles=smi, formula=form, mass=mass, spectra=spectra))
            used.add(k); n += 1
        print(lib, 'molecules', n, f'{time.time() - t0:.0f}s', flush=True)
    del t
    jobs = [(m['key'], m['truth_smiles'], m['formula'], m['mass']) for m in mols]
    with Pool(a.procs, initializer=_init) as P:
        res = dict(P.imap_unordered(candidates, jobs, chunksize=4))
    for m in mols:
        m['cands'] = res[m['key']]
    json.dump(mols, open(f'{OUT}/bench.json', 'w'))
    for lib in LIBS:
        ms = [m for m in mols if m['lib'] == lib]
        nc = [len(m['cands']) for m in ms]
        intier = np.mean([np.isfinite(next(c['pop'] for c in m['cands'] if c['truth'])) for m in ms])
        print(f'{lib}: molecules {len(ms)} | cands mean {np.mean(nc):.1f} | single-candidate {sum(x < 2 for x in nc)} '
              f'| truth in PubChem tier {intier:.2f}', flush=True)
    print('done', f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
