"""Stage 3: the class-3 NP set (truth absent from the PubChem tier) and per-store cover.

Class 3 here = the leak-free NP structure is NOT in the 105.9 M PubChem tier inside its +/-10 ppm
window (stage 2). For those truths, count coverage and same-mass decoys per local store.

Also: the analysis/class3 set (isobench truths absent from the PubChem documentation tier).

python -3.14 -X utf8 analysis/deepseek/big_presence_audit3.py
"""
import json, os, pickle, sys, time
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import pandas as pd

ROOT = r'C:\Users\adity\Downloads\Enveda'
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work')
PPM = 10.0


def load_stores():
    S = {}
    pm = pd.read_parquet(os.path.join(ROOT, 'ext', 'ahmedberatozer__casmi26-v2-pool', 'pool_meta.parquet'),
                         columns=['key', 'mass', 'src']).drop_duplicates('key')
    S['pool'] = dict(keys=pm.key.astype(str).values, mass=pm.mass.values.astype(float), src=pm.src.values)
    c26 = pd.read_parquet(os.path.join(ROOT, 'ext', 'yangkuangou__coconut-2026-10-casmi26-keys',
                                       'coconut_casmi26_keys.parquet'),
                          columns=['official_key14', 'exact_mass']).drop_duplicates('official_key14')
    S['coconut26'] = dict(keys=c26.official_key14.astype(str).str[:14].values,
                          mass=c26.exact_mass.values.astype(float))
    cm = pickle.load(open(os.path.join(ROOT, 'ext', 'prvsiyan__coconut-casmi26-candidates', 'coco_meta.pkl'), 'rb'))
    S['coconut_old'] = dict(keys=np.asarray(cm['keys'], dtype=object).astype(str),
                            mass=np.load(os.path.join(ROOT, 'ext', 'prvsiyan__coconut-casmi26-candidates',
                                                      'coco_mass.npy')).astype(float))
    lot = pd.read_parquet(os.path.join(ROOT, 'ext', 'lotus', 'lotus_ik14_counts.parquet'))
    S['lotus'] = dict(keys=lot.index.astype(str).values, mass=None)
    e2 = pd.read_parquet(os.path.join(ROOT, 'ext', 'extlib2', 'ext2_meta.parquet'),
                         columns=['inchikey14', 'exact_mass', 'source']).drop_duplicates('inchikey14')
    S['extlib2'] = dict(keys=e2.inchikey14.astype(str).str[:14].values,
                        mass=e2.exact_mass.values.astype(float))
    ea = pd.read_parquet(os.path.join(ROOT, 'ext', 'extlibA', 'ext_meta.parquet'),
                         columns=['inchikey14']).drop_duplicates('inchikey14')
    S['extlibA'] = dict(keys=ea.inchikey14.astype(str).str[:14].values, mass=None)
    mb = pd.read_parquet(os.path.join(ROOT, 'ext', 'massbank', 'structures_with_fingerprints.parquet'),
                         columns=['inchikey', 'exact_mass'])
    mb['k14'] = mb.inchikey.astype(str).str[:14]
    mb = mb.drop_duplicates('k14')
    S['massbank'] = dict(keys=mb.k14.values, mass=mb.exact_mass.values.astype(float))
    for tag in ('NATx', 'MEGx', 'MACROx'):
        j = json.load(open(os.path.join(ROOT, 'data', 'analyticon', tag + '_keys.json'), encoding='utf-8'))
        S[tag.lower()] = dict(keys=np.array(list(j.keys()), dtype=object).astype(str), mass=None)
    j = json.load(open(os.path.join(ROOT, 'data', 'selleck', 'selleck_keys.json'), encoding='utf-8'))
    S['selleck'] = dict(keys=np.array(list(j.keys()), dtype=object).astype(str), mass=None)
    bm = pickle.load(open(os.path.join(ROOT, 'ext', 'prvsiyan__chebi-lipidmaps-casmi26', 'bio_meta.pkl'), 'rb'))
    S['chebi_lmsd'] = dict(keys=np.asarray(bm['keys'], dtype=object).astype(str),
                           mass=np.load(os.path.join(ROOT, 'ext', 'prvsiyan__chebi-lipidmaps-casmi26',
                                                     'bio_mass.npy')).astype(float))
    return S


def win_counts(s, mass, ppm=PPM):
    out = np.zeros(len(mass), np.int32)
    if s['mass'] is None:
        return np.full(len(mass), np.nan)
    m = s['mass']; ok = np.isfinite(m)
    m = m[ok]
    o = np.argsort(m, kind='mergesort'); m = m[o]
    for i, t in enumerate(mass):
        lo = np.searchsorted(m, t * (1 - ppm / 1e6), 'left'); hi = np.searchsorted(m, t * (1 + ppm / 1e6), 'right')
        out[i] = hi - lo
    return out


def main():
    t0 = time.time()
    S = load_stores()
    m1 = pd.read_parquet(os.path.join(OUT, 'big_presence_stage1_mols.parquet'))
    m2 = pd.read_parquet(os.path.join(OUT, 'big_presence_stage2_mols.parquet'))
    mols = m1.reset_index(drop=True).join(m2[['pc_truth', 'pc_uniq', 'pool_window', 'pool_marginal']])
    class3 = mols[mols.pc_truth == 0].copy()
    print(f'class-3 NP (absent from PubChem tier): {len(class3)}/{len(mols)}', flush=True)
    keys3 = class3.key.astype(str).values
    mass3 = class3.mass.values.astype(float)

    rows = []
    for name, s in S.items():
        hit = pd.Series(keys3).isin(set(s['keys'])).values
        w = win_counts(s, mass3)
        rows.append(dict(store=name, n_keys=len(s['keys']),
                         class3_hits=int(hit.sum()),
                         hit_rate=round(float(hit.mean()), 4),
                         decoy_median=float(np.nanmedian(w)), decoy_mean=round(float(np.nanmean(w)), 2),
                         decoy_p90=float(np.nanpercentile(w, 90)),
                         hits_per_decoy=round(float(hit.sum()) / max(1e-9, float(np.nanmedian(w) + 0.5)), 1)))
    tab = pd.DataFrame(rows).sort_values(['class3_hits', 'decoy_median'], ascending=[False, True])
    print(tab.to_string(index=False), flush=True)

    # coverage combination: for each class-3 truth, which stores cover it
    cov = {}
    for name, s in S.items():
        cov[name] = pd.Series(keys3).isin(set(s['keys'])).values
    C = pd.DataFrame(cov)
    C['n_stores'] = C.sum(axis=1)
    print('stores per class-3 truth:', C.n_stores.value_counts().sort_index().to_dict())
    print('never covered by any non-pool store:', int((C.drop(columns='pool').sum(axis=1) == 0).sum()),
          '/', len(C))

    # the isobench class3 set (analysis/class3 definition): truths absent from the PubChem doc tier
    b = json.load(open(os.path.join(ROOT, 'work', 'isobench', 'bench.json')))
    miss = [m for m in b if not np.isfinite(next(c['pop'] for c in m['cands'] if c['truth']))]
    mk = [m['key'] for m in miss]
    mm = np.array([m['mass'] for m in miss], float)
    rows2 = []
    for name, s in S.items():
        hit = pd.Series(mk).isin(set(s['keys'])).values
        rows2.append(dict(store=name, hits=int(hit.sum()), n=len(mk),
                          decoy_median=float(np.nanmedian(win_counts(s, mm)))))
    iso = pd.DataFrame(rows2).sort_values('hits', ascending=False)
    print('\nisobench class-3 (truth not in PubChem doc tier), n=%d' % len(mk))
    print(iso.to_string(index=False), flush=True)

    res = dict(n_np=len(mols), n_class3=len(class3),
               class3_table=tab.to_dict('records'),
               isobench_class3=iso.to_dict('records'),
               stores_per_class3=tab[['store']].assign().to_dict('records'))
    json.dump(res, open(os.path.join(OUT, 'big_presence_stage3.json'), 'w'), indent=2, default=float)
    class3[['key', 'smiles', 'formula', 'mass', 'lib']].to_parquet(os.path.join(OUT, 'big_presence_class3_np.parquet'))
    print('done', f'{time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
