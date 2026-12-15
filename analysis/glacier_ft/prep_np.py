"""GLACIER fine-tune data v2 = v1 Enveda-180 timsTOF items + natural-product-like public library spectra.

Why: Enveda-180 is synthetic chemistry (1% of its structures have RDKit NP-likeness > 0; panel truths: 86%), so v1
learned timsTOF + negative mode on the wrong chemistry. v2 adds Orbitrap / QTOF library spectra of NP-like structures
(NP-likeness > 0) in the 10 test adducts, with their own instrument token, so the model keeps NP chemistry while the
Enveda rows (instr 'TIMS' -> a dedicated token in the kernel) teach the timsTOF behaviour.

Outputs in work/glacier_ft_data2 (private dataset ditygr/casmi26-glacier-ft-data2):
  train_items.parquet : v1 columns + instr ('TIMS' | 'Orbitrap' | 'QTOF') + src ('enveda' | library name)
  decoys.parquet      : v1 decoys + decoys of the new library structures
  panel_eval.json, np_score.parquet : copied from v1

python analysis/glacier_ft/prep_np.py
"""
import os, sys, re, time, json, shutil, zlib
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prep_data as PD
import np_scores as NS

ROOT = PD.ROOT
D1 = f'{ROOT}/work/glacier_ft_data'
OUT = f'{ROOT}/work/glacier_ft_data2'
LIB_CAP = 160000
NP_MIN = 0.0


def _nce(s):
    v = [float(x) for x in re.findall(r'[0-9]+\.?[0-9]*', str(s))]
    return float(np.mean(v)) if v else np.nan


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    from casmi.build import LIB_IX
    inv = {v: k for k, v in LIB_IX.items()}
    meta = pd.read_parquet(f'{PD.CACHE}/spec_meta.parquet')
    meta['row'] = np.arange(len(meta))
    st = pd.read_parquet(f'{PD.CACHE}/train_structs.parquet',
                         columns=['inchikey14', 'smiles', 'formula', 'mass', 'n_heavy', 'sid']).set_index('sid', drop=False)
    panel = pd.read_parquet(f'{PD.PANEL}/panel.parquet')
    panel_sids = set(st.sid[st.inchikey14.isin(set(panel.molecule))])
    x = meta[meta.adduct.isin(list(PD.AD_MAP)) & (meta.sid >= 0) & (meta.n_clean >= 5) & meta.instr.isin([1, 2])
             & ~meta.lib.map(inv).str.startswith('enveda') & ~meta.sid.isin(panel_sids)].copy()
    x = x[(x.precursor_error_ppm.abs() <= 10) | x.precursor_error_ppm.isna()]
    x = x[x.sid.map(st.n_heavy) <= PD.MAX_HEAVY]
    # NP-likeness of the library structures (scores of v1 structures reused)
    nps = pd.read_parquet(f'{D1}/np_score.parquet').drop_duplicates('sid').set_index('sid').np_score
    need = sorted(set(x.sid) - set(nps.index))
    if need:
        from multiprocessing import Pool
        with Pool(7, initializer=NS._init) as p:
            sc = p.map(NS._score, list(st.smiles[need]), chunksize=500)
        nps = pd.concat([nps, pd.Series(sc, index=need)])
        nps.rename('np_score').rename_axis('sid').reset_index().to_parquet(f'{OUT}/np_score.parquet', index=False)
    print('library structures', x.sid.nunique(), 'NP scored', len(need), f'{time.time() - t0:.0f}s', flush=True)
    x = x[x.sid.map(nps) > NP_MIN]
    # CE as the runner computes it: NCE units -> mean of the numbers in collision_energy_orig, else mean(ce_ev)
    import pyarrow.parquet as pq
    orig = pq.read_table(f'{ROOT}/data/train.parquet', columns=['collision_energy_orig']).column(0).to_pylist()
    ce = np.where(x.collision_energy_orig_units.values == 'NCE', [_nce(orig[r]) for r in x.row.values], x.ce_mean.values)
    x['ce'] = [PD.ce_bucket(float(c)) for c in ce]
    x = x[np.isfinite(x.ce) & x.collision_energy_orig_units.isin(['NCE', 'eV'])]
    x['instr_tok'] = np.where(x.instr == 1, 'Orbitrap', 'QTOF')
    x = x.sample(frac=1.0, random_state=0)
    x = pd.concat([x.drop_duplicates(['sid', 'adduct', 'instr_tok', 'ce']), x]).drop_duplicates('row')
    x = x.groupby(['sid', 'adduct', 'instr_tok'], sort=False).head(PD.PER_SID_AD).head(LIB_CAP)
    x['split'] = np.where([zlib.crc32(str(s).encode()) % 100 == 0 for s in x.sid.values], 'val', 'train')
    print('NP-like library spectra', len(x), 'structures', x.sid.nunique(), x.adduct.value_counts().to_dict(),
          x.instr_tok.value_counts().to_dict(), f'{time.time() - t0:.0f}s', flush=True)
    off = np.load(f'{PD.CACHE}/spec_off.npy', mmap_mode='r')
    mzs = np.load(f'{PD.CACHE}/spec_mz.npy', mmap_mode='r'); its = np.load(f'{PD.CACHE}/spec_it.npy', mmap_mode='r')
    x = x.sort_values('row')

    def peaks(r):
        mz = np.asarray(mzs[off[r]:off[r + 1]], np.float32); it = np.asarray(its[off[r]:off[r + 1]], np.float32)
        if len(mz) > PD.TOPPEAKS:
            o = np.argsort(-it, kind='stable')[:PD.TOPPEAKS]; o.sort(); mz, it = mz[o], it[o]
        return mz, it / max(float(it.max()), 1e-12)
    pk = [peaks(r) for r in x.row.values]
    lib = pd.DataFrame(dict(row=x.row.values, sid=x.sid.values, smiles=x.sid.map(st.smiles).values,
                            adduct=x.adduct.map(PD.AD_MAP).values, adduct_orig=x.adduct.values, ce=x.ce.values,
                            ce_n=x.ce_n.values, prec=x.precursor_mz.values, split=x.split.values,
                            mz=[p[0] for p in pk], it=[p[1] for p in pk], instr=x.instr_tok.values,
                            src=x.lib.map(inv).values))
    v1 = pd.read_parquet(f'{D1}/train_items.parquet')
    v1['instr'] = 'TIMS'; v1['src'] = 'enveda'
    out = pd.concat([v1, lib], ignore_index=True)
    out.to_parquet(f'{OUT}/train_items.parquet', index=False)
    print('wrote train_items', len(out), out.src.value_counts().to_dict(), f'{time.time() - t0:.0f}s', flush=True)
    # decoys for the new structures
    dec1 = pd.read_parquet(f'{D1}/decoys.parquet')
    new = sorted(set(lib.sid) - set(dec1.sid))
    jobs = [(int(s), st.smiles[s], st.formula[s], float(st.mass[s]), st.inchikey14[s]) for s in new]
    from multiprocessing import Pool
    res = []
    with Pool(7, initializer=PD._winit) as p:
        for n, r in enumerate(p.imap_unordered(PD._decoys, jobs, chunksize=64)):
            res.append(r)
            if n % 10000 == 0:
                print('decoys', n, len(jobs), f'{time.time() - t0:.0f}s', flush=True)
    dec = pd.concat([dec1, pd.DataFrame(res, columns=['sid', 'hard', 'rand', 'n_pool', 'n_pc'])], ignore_index=True)
    dec.to_parquet(f'{OUT}/decoys.parquet', index=False)
    for f in ('panel_eval.json',):
        shutil.copyfile(f'{D1}/{f}', f'{OUT}/{f}')
    if not os.path.exists(f'{OUT}/np_score.parquet'):
        shutil.copyfile(f'{D1}/np_score.parquet', f'{OUT}/np_score.parquet')
    with open(f'{OUT}/dataset-metadata.json', 'w') as f:
        json.dump({'title': 'casmi26 glacier ft data2', 'id': 'ditygr/casmi26-glacier-ft-data2',
                   'licenses': [{'name': 'CC-BY-NC-SA-4.0'}]}, f)
    print('decoys total', len(dec), 'new', len(res), 'done', f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
