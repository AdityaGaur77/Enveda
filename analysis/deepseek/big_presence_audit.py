"""Stage 1 of the presence audit: which local structure store holds the truth, and how many
same-mass decoys would each store add.

Molecule set: sanpier validation-split structures (leak-free for the sanpier scorer) that are
natural products (COCONUT 2026-10 key or LOTUS key) and have a structure record in
ext/sanpier__casmi-spectrum-model-v1/molecules.parquet. Truth structures are never scored here;
only membership and mass-window counts are computed, so no model is involved.

Stores (all matched on InChIKey-14):
  pool      ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet   (710,701; train+COCONUT)
  coconut   ext/prvsiyan__coconut-casmi26-candidates                (436,389)
  coconut26 ext/yangkuangou__coconut-2026-10-casmi26-keys           (723,896)
  bio       ext/prvsiyan__chebi-lipidmaps-casmi26                   (62,744; ChEBI+LIPID MAPS)
  lotus     ext/lotus/lotus_ik14_counts.parquet                     (147,983)
  natx/megx/macrox  data/analyticon/*_keys.json                     (32,524/6,246/3,950)
  selleck   data/selleck/selleck_keys.json                          (3,339)
  massbank  ext/massbank/structures_with_fingerprints.parquet       (20,204)
  extlibA   ext/extlibA/ext_meta.parquet                            (198,581 spectra rows)
  extlib2   ext/extlib2/ext2_meta.parquet                           (490,840 spectra rows)
  pubchem   ext/ahmedberatozer__casmi26-pubchem-tier (stage 2)

python -3.14 -X utf8 analysis/deepseek/big_presence_audit.py [--n 3000]

Writes analysis/deepseek/work/big_presence_stage1.json
"""
import argparse, json, os, sys, time
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import pandas as pd

ROOT = r'C:\Users\adity\Downloads\Enveda'
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work')
PPM = 10.0


def key14_of(smiles, cache={}):
    from rdkit import Chem
    k = cache.get(smiles)
    if k is not None:
        return k
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if m is None:
        k = None
    else:
        from rdkit.Chem.inchi import MolToInchiKey
        try:
            k = MolToInchiKey(m)[:14]
        except Exception:
            k = None
    cache[smiles] = k
    return k


def mass_of(smiles):
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return ExactMolWt(m) if m is not None else np.nan


def load_stores():
    S = {}
    pm = pd.read_parquet(os.path.join(ROOT, 'ext', 'ahmedberatozer__casmi26-v2-pool', 'pool_meta.parquet'),
                         columns=['key', 'mass', 'src'])
    pm = pm.drop_duplicates('key')
    S['pool'] = dict(keys=pm.key.astype(str).values, mass=pm.mass.values.astype(float), src=pm.src.values)
    del pm

    d = os.path.join(ROOT, 'ext', 'prvsiyan__coconut-casmi26-candidates')
    import pickle
    cm = pickle.load(open(os.path.join(d, 'coco_meta.pkl'), 'rb'))
    S['coconut'] = dict(keys=np.asarray(cm['keys'], dtype=object).astype(str),
                        mass=np.load(os.path.join(d, 'coco_mass.npy')).astype(float))
    bm = pickle.load(open(os.path.join(ROOT, 'ext', 'prvsiyan__chebi-lipidmaps-casmi26', 'bio_meta.pkl'), 'rb'))
    S['bio'] = dict(keys=np.asarray(bm['keys'], dtype=object).astype(str),
                    mass=np.load(os.path.join(ROOT, 'ext', 'prvsiyan__chebi-lipidmaps-casmi26', 'bio_mass.npy')).astype(float))
    del cm, bm

    c26 = pd.read_parquet(os.path.join(ROOT, 'ext', 'yangkuangou__coconut-2026-10-casmi26-keys',
                                       'coconut_casmi26_keys.parquet'), columns=['official_key14', 'exact_mass'])
    c26 = c26.drop_duplicates('official_key14')
    S['coconut26'] = dict(keys=c26.official_key14.astype(str).str[:14].values,
                          mass=c26.exact_mass.values.astype(float))

    lot = pd.read_parquet(os.path.join(ROOT, 'ext', 'lotus', 'lotus_ik14_counts.parquet'))
    S['lotus'] = dict(keys=lot.index.astype(str).values, mass=None)

    for tag in ('NATx', 'MEGx', 'MACROx'):
        j = json.load(open(os.path.join(ROOT, 'data', 'analyticon', tag + '_keys.json'), encoding='utf-8'))
        ks = np.array(list(j.keys()), dtype=object).astype(str)
        ms = np.array([mass_of(s) for s in j.values()], float)
        S[tag.lower()] = dict(keys=ks, mass=ms)
    j = json.load(open(os.path.join(ROOT, 'data', 'selleck', 'selleck_keys.json'), encoding='utf-8'))
    S['selleck'] = dict(keys=np.array(list(j.keys()), dtype=object).astype(str),
                        mass=np.array([mass_of(s) for s in j.values()], float))

    mb = pd.read_parquet(os.path.join(ROOT, 'ext', 'massbank', 'structures_with_fingerprints.parquet'),
                         columns=['inchikey', 'exact_mass'])
    mb['k14'] = mb.inchikey.astype(str).str[:14]
    mb = mb.drop_duplicates('k14')
    S['massbank'] = dict(keys=mb.k14.values, mass=mb.exact_mass.values.astype(float))

    ea = pd.read_parquet(os.path.join(ROOT, 'ext', 'extlibA', 'ext_meta.parquet'),
                         columns=['inchikey14', 'precursor_mz', 'adduct'])
    ea = ea.drop_duplicates('inchikey14')
    S['extlibA'] = dict(keys=ea.inchikey14.astype(str).str[:14].values, mass=None)   # mass from precursor later
    e2 = pd.read_parquet(os.path.join(ROOT, 'ext', 'extlib2', 'ext2_meta.parquet'),
                         columns=['inchikey14', 'exact_mass'])
    e2 = e2.drop_duplicates('inchikey14')
    S['extlib2'] = dict(keys=e2.inchikey14.astype(str).str[:14].values, mass=e2.exact_mass.values.astype(float))
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=0, help='cap molecules (0 = all)')
    a = ap.parse_args()
    t0 = time.time()
    S = load_stores()
    for k, v in S.items():
        print(f'{k:10s} {len(v["keys"]):8d} keys  mass={"yes" if v["mass"] is not None else "no"}', flush=True)
    print(f'stores loaded {time.time()-t0:.0f}s', flush=True)

    # ---- molecule set ----------------------------------------------------------------
    mo = pd.read_parquet(os.path.join(ROOT, 'ext', 'sanpier__casmi-spectrum-model-v1', 'molecules.parquet'))
    val = mo[mo.split == 'validation'].copy()
    npk = set(S['coconut26']['keys']) | set(S['lotus']['keys'])
    val['np'] = val.key.astype(str).isin(npk)
    mols = val[val.np].copy()
    print(f'validation structures {len(val)}  NP {len(mols)}', flush=True)

    # instrument + library from train.parquet (small columns only)
    tr = pd.read_parquet(os.path.join(ROOT, 'data', 'train.parquet'),
                         columns=['inchikey14', 'instrument_type', 'ingest_lib', 'adduct', 'num_peaks'])
    tr = tr[tr.inchikey14.isin(set(mols.key.astype(str)))]
    g = tr.groupby('inchikey14').agg(inst=('instrument_type', lambda s: s.mode().iat[0] if len(s.mode()) else ''),
                                     lib=('ingest_lib', lambda s: s.mode().iat[0] if len(s.mode()) else ''),
                                     nspec=('adduct', 'size'), npeaks=('num_peaks', 'max'))
    mols = mols.join(g, on='key')
    mols['inst'] = mols['inst'].fillna('')
    mols['lib'] = mols['lib'].fillna('')
    print('with train spectra', mols.nspec.notna().sum(), ' timsTOF', (mols.inst.str.contains('timsTOF')).sum(), flush=True)
    if a.n:
        mols = mols.sample(min(a.n, len(mols)), random_state=0)

    keys = mols.key.astype(str).values
    mass = mols.mass.values.astype(float)
    K = set(keys)

    # ---- presence ---------------------------------------------------------------------
    rows = []
    for name, s in S.items():
        rows.append(dict(store=name, n_keys=len(s['keys']), n_truth=int(pd.Series(keys).isin(set(s['keys'])).sum())))
    pres = pd.DataFrame(rows)

    # ---- decoys (distinct keys within +/- PPM of the true neutral mass) ----------------
    dec = {}
    for name, s in S.items():
        if s['mass'] is None:
            dec[name] = np.full(len(mass), np.nan)
            continue
        m = s['mass']
        ok = np.isfinite(m)
        m = m[ok]
        kk = s['keys'][ok]
        order = np.argsort(m, kind='mergesort')
        m, kk = m[order], kk[order]
        cnt = np.zeros(len(mass), np.int32)
        for i, t in enumerate(mass):
            lo = np.searchsorted(m, t * (1 - PPM / 1e6), 'left')
            hi = np.searchsorted(m, t * (1 + PPM / 1e6), 'right')
            cnt[i] = hi - lo
        dec[name] = cnt
    dec = pd.DataFrame(dec)

    # ---- class 3 = truth in none of the pipeline stores ------------------------------
    pipe = ['pool', 'coconut', 'coconut26', 'bio', 'lotus', 'extlibA', 'extlib2', 'massbank']
    inany = np.zeros(len(keys), bool)
    for name in pipe:
        inany |= pd.Series(keys).isin(set(S[name]['keys'])).values
    mols['class3'] = ~inany
    print(f'class-3 (absent from every non-PubChem store): {int(mols.class3.sum())}/{len(mols)}', flush=True)

    res = dict(n_val=len(val), n_np=len(mols), ppm=PPM,
               presence=pres.to_dict('records'),
               class3_n=int(mols.class3.sum()),
               decoy_median={c: float(np.nanmedian(dec[c])) for c in dec.columns},
               decoy_p90={c: float(np.nanpercentile(dec[c], 90)) for c in dec.columns})
    print(pres.to_string(), flush=True)
    print('decoy median', res['decoy_median'], flush=True)
    print('decoy p90', res['decoy_p90'], flush=True)

    mols[['key', 'smiles', 'formula', 'mass', 'inst', 'lib', 'nspec', 'class3']].assign(
        **{('d_' + c): dec[c].values for c in dec.columns}).to_parquet(
        os.path.join(OUT, 'big_presence_stage1_mols.parquet'))
    json.dump(res, open(os.path.join(OUT, 'big_presence_stage1.json'), 'w'), indent=2)
    print('done', f'{time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
