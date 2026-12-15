"""Stage 4 (the real class-3 population): public-train structures the a511 candidate pool does NOT contain.

Why this population: on the sanpier validation split the answer is always in the pool (27,382/27,383),
because that split is drawn from the same public-train structure list the pool was built from. So the
validation split cannot measure class 3 at all. The only labelled population that mirrors "truth is in no
candidate list" is the set of public-train structures with real spectra whose key is absent from the
710,701-row candidate pool (train + COCONUT + COCONUT-2026-10 add-on). For those, the pool channel
provably cannot propose the truth; the question is whether any other local structure store does, and at
what same-mass decoy cost.

No model is trained on anything here: coverage/decoy counts are pure structure-set arithmetic.

  python -3.14 -X utf8 analysis/deepseek/big_presence_stage4.py
Writes analysis/deepseek/work/big_presence_stage4.json + big_presence_class3_pool.parquet
"""
import json, os, pickle, sys, time
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import pandas as pd

ROOT = r'C:\Users\adity\Downloads\Enveda'
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work')
PPM = 10.0
PC = os.path.join(ROOT, 'ext', 'ahmedberatozer__casmi26-pubchem-tier')
POP = os.path.join(ROOT, 'ext', 'dmitriigluzdov__casmi26-pubchem-popularity-prior')


def smi_mass(s):
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    return ExactMolWt(m) if m is not None else np.nan


def load_stores():
    S = {}
    pm = pd.read_parquet(os.path.join(ROOT, 'ext', 'ahmedberatozer__casmi26-v2-pool', 'pool_meta.parquet'),
                         columns=['key', 'mass', 'src'])
    S['pool'] = dict(keys=pm.key.astype(str).values, mass=pm.mass.values.astype(float))
    del pm
    d = os.path.join(ROOT, 'ext', 'prvsiyan__coconut-casmi26-candidates')
    cm = pickle.load(open(os.path.join(d, 'coco_meta.pkl'), 'rb'))
    S['coconut_old'] = dict(keys=np.asarray(cm['keys'], dtype=object).astype(str),
                            mass=np.load(os.path.join(d, 'coco_mass.npy')).astype(float))
    del cm
    c26 = pd.read_parquet(os.path.join(ROOT, 'ext', 'yangkuangou__coconut-2026-10-casmi26-keys',
                                       'coconut_casmi26_keys.parquet'),
                          columns=['official_key14', 'exact_mass']).drop_duplicates('official_key14')
    S['coconut26'] = dict(keys=c26.official_key14.astype(str).str[:14].values,
                          mass=c26.exact_mass.values.astype(float))
    del c26
    lot = pd.read_parquet(os.path.join(ROOT, 'ext', 'lotus', 'lotus_ik14_counts.parquet'))
    lm = pd.read_csv(os.path.join(ROOT, 'ext', 'lotus', '230106_frozen_metadata.csv.gz'),
                     usecols=['structure_inchikey', 'structure_exact_mass'], low_memory=False)
    lm['k14'] = lm.structure_inchikey.astype(str).str[:14]
    lm = lm.dropna(subset=['structure_exact_mass']).drop_duplicates('k14')
    S['lotus'] = dict(keys=lot.index.astype(str).values, mass=None)
    S['lotus_m'] = dict(keys=lm.k14.values, mass=lm.structure_exact_mass.values.astype(float))
    bm = pickle.load(open(os.path.join(ROOT, 'ext', 'prvsiyan__chebi-lipidmaps-casmi26', 'bio_meta.pkl'), 'rb'))
    S['chebi_lmsd'] = dict(keys=np.asarray(bm['keys'], dtype=object).astype(str),
                           mass=np.load(os.path.join(ROOT, 'ext', 'prvsiyan__chebi-lipidmaps-casmi26',
                                                     'bio_mass.npy')).astype(float))
    del bm
    for tag in ('NATx', 'MEGx', 'MACROx'):
        j = json.load(open(os.path.join(ROOT, 'data', 'analyticon', tag + '_keys.json'), encoding='utf-8'))
        S[tag.lower()] = dict(keys=np.array(list(j.keys()), dtype=object).astype(str),
                              mass=np.array([smi_mass(s) for s in j.values()], float))
    j = json.load(open(os.path.join(ROOT, 'data', 'selleck', 'selleck_keys.json'), encoding='utf-8'))
    S['selleck'] = dict(keys=np.array(list(j.keys()), dtype=object).astype(str),
                        mass=np.array([smi_mass(s) for s in j.values()], float))
    mb = pd.read_parquet(os.path.join(ROOT, 'ext', 'massbank', 'structures_with_fingerprints.parquet'),
                         columns=['inchikey', 'exact_mass'])
    mb['k14'] = mb.inchikey.astype(str).str[:14]
    mb = mb.drop_duplicates('k14')
    S['massbank'] = dict(keys=mb.k14.values, mass=mb.exact_mass.values.astype(float))
    e2 = pd.read_parquet(os.path.join(ROOT, 'ext', 'extlib2', 'ext2_meta.parquet'),
                         columns=['inchikey14', 'exact_mass']).drop_duplicates('inchikey14')
    S['extlib2'] = dict(keys=e2.inchikey14.astype(str).str[:14].values,
                        mass=e2.exact_mass.values.astype(float))
    ea = pd.read_parquet(os.path.join(ROOT, 'ext', 'extlibA', 'ext_meta.parquet'),
                         columns=['inchikey14']).drop_duplicates('inchikey14')
    S['extlibA'] = dict(keys=ea.inchikey14.astype(str).str[:14].values, mass=None)
    return S


def sorted_mass(s):
    m = np.asarray(s['mass'], float)
    ok = np.isfinite(m)
    m = m[ok]
    return np.sort(m, kind='mergesort')


def win(m_sorted, mass, ppm=PPM):
    lo = np.searchsorted(m_sorted, mass * (1 - ppm / 1e6), 'left')
    hi = np.searchsorted(m_sorted, mass * (1 + ppm / 1e6), 'right')
    return hi - lo


def win_keys(m_sorted, keys_sorted, t, ppm=PPM):
    lo = int(np.searchsorted(m_sorted, t * (1 - ppm / 1e6), 'left'))
    hi = int(np.searchsorted(m_sorted, t * (1 + ppm / 1e6), 'right'))
    return set(keys_sorted[lo:hi].tolist())


def main():
    t0 = time.time()
    S = load_stores()
    for k, v in S.items():
        print(f'{k:12s} {len(v["keys"]):8d} keys  mass={"yes" if v["mass"] is not None else "no"}', flush=True)
    pool_keys = set(S['pool']['keys'])

    # ---- truth population: public-train structures absent from the pool ----------------
    cols = ['inchikey14', 'normalized_smiles', 'molecular_formula', 'instrument_type', 'num_peaks']
    tr = pd.read_parquet(os.path.join(ROOT, 'data', 'train.parquet'), columns=cols)
    print('train rows', len(tr), f'{time.time()-t0:.0f}s', flush=True)
    tr['k14'] = tr.inchikey14.astype(str)
    g = tr.groupby('k14').agg(smi=('normalized_smiles', 'first'), formula=('molecular_formula', 'first'),
                              inst=('instrument_type', 'first'), npk=('num_peaks', 'max'), n=('num_peaks', 'size'))
    del tr
    g['in_pool'] = g.index.isin(pool_keys)
    n_train, n_in_pool = len(g), int(g.in_pool.sum())
    print('train structures', n_train, 'in pool', n_in_pool,
          'absent', n_train - n_in_pool, f'{time.time()-t0:.0f}s', flush=True)
    c3 = g[~g.in_pool].copy()
    del g
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    mm = [Chem.MolFromSmiles(s) for s in c3.smi]
    c3['mass'] = [ExactMolWt(m) if m is not None else np.nan for m in mm]
    c3['ok'] = [m is not None for m in mm]
    print('class3 valid smiles', int(c3.ok.sum()), 'of', len(c3), flush=True)
    c3 = c3[c3.ok & c3.mass.between(157, 1159)].copy()
    print('class3 in 157-1159 Da:', len(c3), f'{time.time()-t0:.0f}s', flush=True)
    keys = c3.index.to_numpy()
    mass = c3.mass.to_numpy(float)

    # ---- presence + marginal decoys ---------------------------------------------------
    # marginal decoy = a same-mass key the store would add that the pool window does not already have
    pm_all = np.asarray(S['pool']['mass'], float)
    pk_all = np.asarray(S['pool']['keys'])
    o = np.argsort(pm_all, kind='mergesort')
    pool_sorted, pool_ksorted = pm_all[o], pk_all[o]
    n_pool_win = win(pool_sorted, mass)
    pool_wins = [win_keys(pool_sorted, pool_ksorted, t) for t in mass]
    del pm_all, pk_all
    rows = []
    for name, s in S.items():
        hit = np.isin(keys, s['keys'])
        if s['mass'] is None:
            med = mean = p90 = 0.0
        else:
            sm = np.asarray(s['mass'], float)
            sk = np.asarray(s['keys'])
            ok = np.isfinite(sm)
            sm, sk = sm[ok], sk[ok]
            oo = np.argsort(sm, kind='mergesort')
            sm, sk = sm[oo], sk[oo]
            marg = np.zeros(len(mass), np.int32)
            if name != 'pool':
                for i, t in enumerate(mass):
                    w = win_keys(sm, sk, t)
                    marg[i] = len(w - pool_wins[i])
            med = float(np.median(marg)); mean = round(float(marg.mean()), 2)
            p90 = float(np.percentile(marg, 90))
        rows.append(dict(store=name, n_store=len(s['keys']), hits=int(hit.sum()),
                         hit_rate=round(float(hit.mean()), 4),
                         marg_decoy_median=med, marg_decoy_mean=mean, marg_decoy_p90=p90,
                         hits_per_marg_decoy=round(float(hit.sum()) / (med + 1.0), 1)))
        print(rows[-1], f'{time.time()-t0:.0f}s', flush=True)
    tab = pd.DataFrame(rows)

    cov = pd.DataFrame({name: np.isin(keys, S[name]['keys']) for name in S})
    cov.drop(columns=['pool'], inplace=True)
    print('stores per class3 truth (non-pool):', cov.sum(1).value_counts().sort_index().to_dict(), flush=True)
    print('covered by no non-pool store:', int((cov.sum(1) == 0).sum()), '/', len(cov), flush=True)

    pcm = np.load(os.path.join(PC, 'pc_mass.npy'), mmap_mode='r')
    pck = np.load(os.path.join(POP, 'pc_ik14.npy'), mmap_mode='r')
    inpc = np.zeros(len(keys), bool)
    pcw = win(pcm, mass)
    for i, (k, t, w) in enumerate(zip(keys, mass, pcw)):
        if w <= 0:
            continue
        lo = int(np.searchsorted(pcm, t * (1 - PPM / 1e6), 'left'))
        inpc[i] = k.encode() in set(np.unique(pck[lo:lo + int(w)]).tolist())
    print('class3 truths present in 105.9M PubChem tier:', int(inpc.sum()), '/', len(keys), flush=True)
    print('pubchem window median', float(np.median(pcw)), 'p90', float(np.percentile(pcw, 90)), flush=True)

    res = dict(n_train_struct=n_train, n_train_in_pool=n_in_pool,
               n_class3=len(c3), ppm=PPM, table=tab.to_dict('records'),
               union_none=int((cov.sum(1) == 0).sum()),
               pc_present=int(inpc.sum()), pc_window_median=float(np.median(pcw)),
               stores_per_truth=cov.sum(1).value_counts().sort_index().to_dict(),
               covered_by=cov.sum(1).to_dict())
    json.dump(res, open(os.path.join(OUT, 'big_presence_stage4.json'), 'w'), indent=2, default=float)
    c3.reset_index().rename(columns={'k14': 'key'}).assign(pc=inpc, **{
        'in_' + n: cov[n].to_numpy() for n in cov.columns})[
        ['key', 'smi', 'formula', 'mass', 'inst', 'n', 'pc'] + ['in_' + n for n in cov.columns]
    ].to_parquet(os.path.join(OUT, 'big_presence_class3_pool.parquet'))
    print('done', f'{time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
