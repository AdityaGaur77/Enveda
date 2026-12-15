"""The GO/NO-GO test for the presence route.

Population: the 4,243 public-train structures absent from the 710,701-row candidate pool
(analysis/deepseek/big_presence_stage4.py). For them the pool channel cannot propose the truth.
Question: if we add a *second* structure store as a scored candidate source, where does the truth land,
and how many same-mass decoys does the store add on top of the pool window?

Candidate list per molecule = the closest <=60 pool structures inside +/-10 ppm (the list the pipeline
would already build; all decoys for these molecules) plus the closest <=40 structures of the added store.
Scoring = the untrained MetFrag-lite `frag_rescore` (cfg=None, the forum-default setting). No trained
model touches the ranking, so nothing can leak; the truth is never inserted by hand.

Control: 120 pool-covered molecules, scored on the pool window alone AND on pool window + store window,
which measures the dilution the store costs where the pipeline already has the truth.

  python -3.14 -X utf8 analysis/deepseek/big_presence_test.py  -> work/big_presence_test.json
"""
import argparse, importlib.util, json, os, sys, time
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import pandas as pd
from multiprocessing import Pool

ROOT = r'C:\Users\adity\Downloads\Enveda'
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work')
CACHE = os.path.join(OUT, 'big_presence_stores.pkl')
FRAG = os.path.join(ROOT, 'analysis', 'hardbench', 'vendor', 'frag_rescore.py')
PPM = 10.0
_W = {}
_F = {}

STORES = ['LOTUS', 'extlib2', 'MassBank', 'MEGx', 'Selleck']


def build_stores():
    import pickle
    if os.path.exists(CACHE):
        return pickle.load(open(CACHE, 'rb'))
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    S = {}
    for tag in ('NATx', 'MEGx', 'MACROx', 'Selleck'):
        p = os.path.join(ROOT, 'data', 'analyticon' if tag != 'Selleck' else 'selleck', tag + '_keys.json')
        j = json.load(open(p, encoding='utf-8'))
        ks = np.array(list(j.keys()), dtype=object).astype(str)
        ss = list(j.values())
        ms = np.array([ExactMolWt(m) if (m := Chem.MolFromSmiles(s)) is not None else np.nan for s in ss], float)
        S[tag] = (ks, ss, ms)
    lm = pd.read_csv(os.path.join(ROOT, 'ext', 'lotus', '230106_frozen_metadata.csv.gz'),
                     usecols=['structure_inchikey', 'structure_smiles_2D', 'structure_exact_mass'],
                     low_memory=False).dropna(subset=['structure_smiles_2D', 'structure_exact_mass'])
    lm['k14'] = lm.structure_inchikey.astype(str).str[:14]
    lm = lm.drop_duplicates('k14')
    S['LOTUS'] = (lm.k14.values.astype(str), lm.structure_smiles_2D.astype(str).tolist(),
                  lm.structure_exact_mass.values.astype(float))
    mb = pd.read_parquet(os.path.join(ROOT, 'ext', 'massbank', 'structures_with_fingerprints.parquet'),
                         columns=['inchikey', 'smiles', 'exact_mass'])
    mb['k14'] = mb.inchikey.astype(str).str[:14]
    mb = mb.drop_duplicates('k14')
    S['MassBank'] = (mb.k14.values.astype(str), mb.smiles.astype(str).tolist(),
                     mb.exact_mass.values.astype(float))
    e2 = pd.read_parquet(os.path.join(ROOT, 'ext', 'extlib2', 'ext2_meta.parquet'),
                         columns=['inchikey14', 'normalized_smiles', 'exact_mass']).drop_duplicates('inchikey14')
    S['extlib2'] = (e2.inchikey14.astype(str).str[:14].values, e2.normalized_smiles.astype(str).tolist(),
                    e2.exact_mass.values.astype(float))
    for k in list(S):
        ks, ss, ms = S[k]
        ms = np.asarray(ms, float)
        ss = np.asarray(ss, dtype=object)
        ok = np.isfinite(ms)
        ks, ss, ms = np.asarray(ks, dtype=object)[ok], ss[ok], ms[ok]
        o = np.argsort(ms, kind='mergesort')
        S[k] = (ks[o].astype(str), ss[o].tolist(), ms[o])
    pickle.dump(S, open(CACHE, 'wb'))
    return S


def _init():
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    sys.path.insert(0, os.path.dirname(FRAG))
    import frag_rescore as m          # import by module name so numba's on-disk cache resolves
    _F['m'] = m
    S = build_stores()
    W = {'stores': S}
    pm = pd.read_parquet(os.path.join(ROOT, 'ext', 'ahmedberatozer__casmi26-v2-pool', 'pool_meta.parquet'),
                         columns=['key', 'smiles', 'mass'])
    m_ = pm.mass.values.astype(float)
    o = np.argsort(m_, kind='mergesort')
    W['pm'] = m_[o]
    W['pk'] = pm.key.astype(str).values[o]
    W['ps'] = pm.smiles.astype(str).values[o]
    _W['w'] = W


def window(S, store, t, n):
    ks, ss, ms = S[store]
    ok = np.isfinite(ms)
    if not ok.all():
        ks, ss, ms = ks[ok], np.asarray(ss, dtype=object)[ok], ms[ok]
    lo = int(np.searchsorted(ms, t * (1 - PPM / 1e6), 'left'))
    hi = int(np.searchsorted(ms, t * (1 + PPM / 1e6), 'right'))
    if hi <= lo:
        return []
    order = np.argsort(np.abs(ms[lo:hi] - t), kind='mergesort')[:n]
    out, seen = [], set()
    for i in order:
        k = str(ks[lo + i])
        if k in seen:
            continue
        seen.add(k)
        out.append((k, ss[lo + i]))
    return out


def pool_cands(t, n=60):
    W = _W['w']
    m = W['pm']
    lo = int(np.searchsorted(m, t * (1 - PPM / 1e6), 'left'))
    hi = int(np.searchsorted(m, t * (1 + PPM / 1e6), 'right'))
    if hi <= lo:
        return []
    order = np.argsort(np.abs(m[lo:hi] - t), kind='mergesort')[:n]
    out, seen = [], set()
    for i in order:
        k = str(W['pk'][lo + i])
        if k in seen:
            continue
        seen.add(k)
        out.append((k, W['ps'][lo + i]))
    return out


def rank_of(sc, ti):
    s = np.array([np.nan if v is None else v for v in sc], float)
    s = np.nan_to_num(s, nan=-1e9)
    t = s[ti]
    return 1 + int((s > t).sum() + (s[np.arange(len(s)) != ti] == t).sum())


def job(item):
    kind, key, mass, spectra, store = item
    base = pool_cands(mass)
    bk = {k for k, _ in base}
    extra = [c for c in window(_W['w']['stores'], store, mass, 40) if c[0] not in bk]
    keys0 = [k for k, _ in base]
    keys1 = keys0 + [k for k, _ in extra]
    if kind == 'ctrl':
        if key not in keys1:
            return None
        smis = [s for _, s in base] + [s for _, s in extra]
        sc = _F['m'].score_molecule(spectra, smis, cfg=None, cache={}) if smis else []
        ti = keys1.index(key)
        return dict(kind=kind, store=store, n=len(keys1), n_extra=len(extra),
                    rank=int(rank_of(sc, ti)), rank0=int(rank_of(sc, keys0.index(key))))
    if key not in keys1:
        return None
    smis = [s for _, s in base] + [s for _, s in extra]
    sc = _F['m'].score_molecule(spectra, smis, cfg=None, cache={}) if smis else []
    return dict(kind=kind, store=store, n=len(keys1), n_extra=len(extra),
                rank=int(rank_of(sc, keys1.index(key))), rank0=None)


def spectra_by_key(keys, cols):
    tr = pd.read_parquet(os.path.join(ROOT, 'data', 'train.parquet'), columns=cols,
                         filters=[('inchikey14', 'in', sorted(keys))])
    out = {}
    for r in tr.itertuples():
        k = str(r.inchikey14)
        out.setdefault(k, []).append(dict(
            mz=np.asarray(r.ms2_mzs, float), it=np.asarray(r.ms2_normalized_intensities, float),
            adduct=r.adduct, prec=float(r.precursor_mz), mode=1 if r.ionization_mode == 'positive' else -1))
    for k in out:
        out[k] = out[k][:2]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n3', type=int, default=110)
    ap.add_argument('--nctrl', type=int, default=120)
    ap.add_argument('--procs', type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()
    c3 = pd.read_parquet(os.path.join(OUT, 'big_presence_class3_pool.parquet'))
    c3['key'] = c3.key.astype(str)
    flag = {'LOTUS': 'in_lotus_m', 'extlib2': 'in_extlib2', 'MassBank': 'in_massbank',
            'MEGx': 'in_megx', 'Selleck': 'in_selleck'}
    print('class3 cols', list(c3.columns), flush=True)
    rng = np.random.default_rng(0)
    picks = []
    for s in STORES:
        sub = c3[c3[flag[s]]]
        if len(sub):
            idx = rng.choice(len(sub), min(a.n3, len(sub)), replace=False)
            picks += [(s, i) for i in sub.index[idx]]
    want = sorted({c3.loc[i, 'key'] for _, i in picks})
    print('class3 picks', len(picks), 'unique', len(want), f'{time.time()-t0:.0f}s', flush=True)

    cols = ['inchikey14', 'adduct', 'ionization_mode', 'precursor_mz', 'ms2_mzs',
            'ms2_normalized_intensities']
    sp = spectra_by_key(want, cols)
    print('class3 with spectra', len(sp), f'{time.time()-t0:.0f}s', flush=True)
    truth_of = dict(zip(c3.key, c3.smi))
    mass_of = dict(zip(c3.key, c3.mass))
    jobs, seen = [], set()
    for s, i in picks:
        k = c3.loc[i, 'key']
        if k in seen or k not in sp:
            continue
        seen.add(k)
        jobs.append(('c3', k, float(mass_of[k]), sp[k], s))
    print('class3 jobs', len(jobs), flush=True)

    pm = pd.read_parquet(os.path.join(ROOT, 'ext', 'ahmedberatozer__casmi26-v2-pool', 'pool_meta.parquet'),
                         columns=['key', 'mass'])
    pm['key'] = pm.key.astype(str)
    cm = dict(zip(pm.key, pm.mass.astype(float)))
    exclude = set(c3.key)
    cand = [k for k in pm.key.values if k not in exclude]
    rng.shuffle(cand)
    ctrl = cand[:a.nctrl * 4]
    spc = spectra_by_key(ctrl, cols)
    print('control with spectra', len(spc), f'{time.time()-t0:.0f}s', flush=True)
    n = 0
    for j, k in enumerate(ctrl):
        if n >= a.nctrl:
            break
        if k not in spc:
            continue
        jobs.append(('ctrl', k, float(cm[k]), spc[k], STORES[n % len(STORES)]))
        n += 1
    print('total jobs', len(jobs), f'{time.time()-t0:.0f}s', flush=True)

    with Pool(a.procs, initializer=_init) as P:
        res = [r for r in P.map(job, jobs, chunksize=2) if r]
    print('scored', len(res), f'{time.time()-t0:.0f}s', flush=True)
    rows = pd.DataFrame(res)

    out = {}
    for kind in ('c3', 'ctrl'):
        d = rows[rows.kind == kind]
        if not len(d):
            continue
        out[kind] = dict(n=len(d), top1=float((d['rank'] == 1).mean()),
                         top5=float((d['rank'] <= 5).mean()),
                         top25=float((d['rank'] <= 25).mean()),
                         mrr=float((1.0 / d['rank']).mean()),
                         median_rank=float(d['rank'].median()),
                         median_extra=float(d.n_extra.median()))
        if kind == 'ctrl':
            out[kind]['mrr_pool_only'] = float((1.0 / d['rank0']).mean())
            out[kind]['top1_pool_only'] = float((d['rank0'] == 1).mean())
            dn = d[d.n_extra > 0]
            if len(dn):
                out[kind]['fired'] = dict(n=len(dn), mrr=float((1.0 / dn['rank']).mean()),
                                          mrr_pool_only=float((1.0 / dn['rank0']).mean()),
                                          top1=float((dn['rank'] == 1).mean()),
                                          top1_pool_only=float((dn['rank0'] == 1).mean()),
                                          median_extra=float(dn.n_extra.median()))
        print(kind, out[kind], flush=True)
    per = {}
    for s in STORES:
        d = rows[(rows.kind == 'c3') & (rows.store == s)]
        if len(d):
            per[s] = dict(n=len(d), top1=float((d['rank'] == 1).mean()),
                          top5=float((d['rank'] <= 5).mean()), mrr=float((1.0 / d['rank']).mean()),
                          median_rank=float(d['rank'].median()), median_extra=float(d.n_extra.median()))
            print(s, per[s], flush=True)
    json.dump(dict(main=out, per_store=per, rows=rows.to_dict('records')),
              open(os.path.join(OUT, 'big_presence_test.json'), 'w'), indent=2)
    print('done', f'{time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
