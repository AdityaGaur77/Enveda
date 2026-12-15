"""Idea 3, forward and reverse: does the residue exist under a different identity?

Population: the 894 timsTOF class-3 truths of `big_presence_class3_pool.parquet` that are in no local
store (none of in_lotus_m/in_extlib2/in_massbank/in_megx/in_selleck/in_extlibA/in_natx/in_macrox/
in_chebi_lmsd/in_coconut_old/in_coconut26).

Canonical form, in the order the brief asks for:
  largest fragment (FragmentParent) -> charge neutralise (Uncharger) -> tautomer canonical
  (TautomerEnumerator) -> stereochemistry stripped -> InChIKey first block (14 chars).

Membership tests, per store:
  RAW   truth raw key  in  store raw keys      (baseline; 0 for these molecules by construction)
  FWD   canon(truth)   in  store raw keys      (truth held under a variant form)
  REV   truth raw key  in  store canon keys    (store holds a variant of the truth)
  BOTH  canon(truth)   in  store canon keys

Store 1, the 710,701-row pool. Its `key` column turns out to *already be* the tautomer-canonical
InChIKey-14 (3999/4000 rows of a random sample; see the report), so FWD against that column is the
pool canonical-key test, and REV reduces to RAW unless the pool's canonicalisation is re-derived. Both
directions are measured:
  FWD  = canon(truth) in set(pool.key)                      exact, whole pool
  REV  = truth raw key in canon(50,000 random pool rows)     sample, because the column is already
                                                             canonical and re-deriving it for 710 k
                                                             rows costs 40 min for no new information
Store 2, the 105.9 M PubChem tier:
  FWD  = canon(truth) in pc_ik14, an exact scan of all 105,875,489 keys
  REV  = truth raw key in canon(tier window), the 60 closest-by-mass structures inside +/-10 ppm
         (tautomer enumeration over the full ~8 k window x 894 is not affordable; the cap is stated)

  py -3.14 -X utf8 analysis/deepseek/big_identity_canon.py  -> work/big_identity_canon.json
"""
import os, sys, json, time
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import pandas as pd
from multiprocessing import Pool

ROOT = r'C:\Users\adity\Downloads\Enveda'
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work')
POOL = os.path.join(ROOT, 'ext', 'ahmedberatozer__casmi26-v2-pool', 'pool_meta.parquet')
PC = os.path.join(ROOT, 'ext', 'ahmedberatozer__casmi26-pubchem-tier')
POP = os.path.join(ROOT, 'ext', 'dmitriigluzdov__casmi26-pubchem-popularity-prior')
PPM = 10.0
DEPTH = 60
SAMPLE = 8_000
_T = {}


def _init():
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    from rdkit.Chem.MolStandardize import rdMolStandardize
    e = rdMolStandardize.TautomerEnumerator()
    e.SetMaxTautomers(256)          # a few COCONUT records enumerate without bound otherwise
    e.SetMaxTransforms(2000)
    _T['fp'] = rdMolStandardize.FragmentParent
    _T['unch'] = rdMolStandardize.Uncharger()
    _T['taut'] = e


def canon(smi):
    """-> dict(smi, ik14, formula) of the canonical neutral parent, or None."""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None or m.GetNumAtoms() == 0:
        return None
    try:
        if m.GetNumAtoms() > 1:
            big = _T['fp'](m)
            if big is not None and big.GetNumAtoms() > 0:
                m = big
        m = _T['unch'].uncharge(m)
        m = _T['taut'].Canonicalize(m)
        Chem.RemoveStereochemistry(m)
        return dict(smi=Chem.MolToSmiles(m), ik14=Chem.MolToInchiKey(m)[:14],
                    formula=rdMolDescriptors.CalcMolFormula(m))
    except Exception:
        return None


def _work(smi):
    return canon(smi)


def pmap_guard(fn, items, chunk=1000, timeout=240, nproc=8):
    """Pool.map in chunks with a wall-clock guard: a COCONUT record can make tautomer enumeration
    explode, and one such molecule must not stall the run. Timed-out rows come back as None."""
    out = []
    for s in range(0, len(items), chunk):
        part = items[s:s + chunk]
        p = Pool(nproc, initializer=_init)
        try:
            out.extend(p.map_async(fn, part, chunksize=max(1, len(part) // nproc)).get(timeout))
        except Exception as e:
            p.terminate()
            print(f'  chunk {s}-{s+len(part)} failed ({type(e).__name__}), {len(part)} dropped',
                  flush=True)
            out.extend([None] * len(part))
        finally:
            p.close()
            p.join()
    return out


def _arr(name):
    p = os.path.join(PC, name)
    if p not in _T:
        _T[p] = np.load(p, mmap_mode='r')
    return _T[p]


def tier_job(item):
    key, mass, ik_raw, ik_can = item
    m_ = _arr('pc_mass.npy')
    lo = int(np.searchsorted(m_, mass * (1 - PPM / 1e6), 'left'))
    hi = int(np.searchsorted(m_, mass * (1 + PPM / 1e6), 'right'))
    nwin = hi - lo
    if nwin <= 0:
        return dict(key=key, n_win=0, n_canon=0, rev=False, both=False, ex=[])
    idx = np.arange(lo, hi)
    if nwin > DEPTH:
        d = np.abs(np.asarray(m_[lo:hi], np.float64) - mass)
        idx = idx[np.argsort(d, kind='stable')[:DEPTH]]
    off, smi = _arr('pc_off.npy'), _arr('pc_smiles.npy')
    keys, ex = set(), []
    for i in idx:
        s = bytes(smi[off[i]:off[i + 1]]).decode('ascii', 'ignore')
        c = canon(s)
        if c:
            keys.add(c['ik14'])
            if len(ex) < 2:
                ex.append([s, c['smi'], c['ik14']])
    return dict(key=key, n_win=int(nwin), n_canon=len(keys),
                rev=bool(ik_raw in keys), both=bool(ik_can in keys), ex=ex)


def main():
    t0 = time.time()
    c3 = pd.read_parquet(os.path.join(OUT, 'big_presence_class3_pool.parquet'))
    c3['key'] = c3.key.astype(str)
    flags = [c for c in c3.columns if c.startswith('in_')]
    tim = c3[c3.inst.astype(str).str.contains('tims', case=False)].copy()
    t3 = tim[~tim[flags].any(axis=1)].copy().reset_index(drop=True)
    print('tims class3', len(tim), 'in no store', len(t3), flush=True)

    # ---- 1. canonicalise the truths
    res = pmap_guard(_work, t3.smi.tolist(), chunk=900, timeout=600)
    keep = [i for i, r in enumerate(res) if r]
    t3 = t3.iloc[keep].reset_index(drop=True)
    res = [res[i] for i in keep]
    t3['ik_raw'] = t3.key.str[:14]
    t3['ik_can'] = [r['ik14'] for r in res]
    t3['smi_can'] = [r['smi'] for r in res]
    t3['formula_can'] = [r['formula'] for r in res]
    t3['key_changed'] = t3.ik_can != t3.ik_raw
    print('truths canonicalised', len(t3), '| canon key != truth key', int(t3.key_changed.sum()),
          f'{time.time()-t0:.0f}s', flush=True)

    # ---- 2. pool
    pm = pd.read_parquet(POOL, columns=['key', 'smiles', 'formula', 'mass', 'src'])
    pm['key'] = pm.key.astype(str)
    pool_keys = set(pm.key.tolist())
    pool_smi = set(pm.smiles.tolist())
    raw = set(t3.ik_raw) & pool_keys
    fwd = set(t3.ik_can) & pool_keys
    print('pool RAW', len(raw), 'FWD', len(fwd),
          '| verbatim SMILES in pool', int(t3.smi.isin(pool_smi).sum()), f'{time.time()-t0:.0f}s',
          flush=True)

    sub = pm.iloc[np.random.default_rng(0).choice(len(pm), SAMPLE, replace=False)]
    sc = pmap_guard(_work, sub.smiles.tolist(), chunk=1000, timeout=180)
    paired = [(x, k) for x, k in zip(sc, sub.key.tolist()) if x is not None]
    sub_can = set(x['ik14'] for x, _ in paired)
    sub_agree = float(np.mean([x['ik14'] == k for x, k in paired])) if paired else 0.0
    rev = set(t3.ik_raw) & sub_can
    print('pool sample', len(paired), 'canon==stored key', round(sub_agree, 5),
          'REV hits', len(rev), f'{time.time()-t0:.0f}s', flush=True)

    def pairs(iks, how):
        out = []
        for ik in sorted(iks)[:10]:
            if how == 'fwd':
                trow = t3[t3.ik_can == ik].iloc[0]
                margs = pm[pm.key == ik]
            else:
                trow = t3[t3.ik_raw == ik].iloc[0]
                margs = pm[pm.key == ik]
            if not len(margs):
                continue
            prow = margs.iloc[0]
            out.append(dict(truth_key=trow.key, truth_smi=trow.smi, truth_smi_can=trow.smi_can,
                            truth_formula=trow.formula, truth_ik_raw=trow.ik_raw,
                            truth_ik_can=trow.ik_can, pool_smi=prow.smiles, pool_key=prow.key,
                            pool_formula=prow.formula, pool_mass=float(prow.mass),
                            pool_src=int(prow.src), identical_smiles=bool(prow.smiles == trow.smi)))
        return out

    ex_fwd = pairs(set(fwd), 'fwd')

    # ---- 3. tier, raw keys: exact scan of the whole array
    want = np.array(sorted(set(t3.ik_can) | set(t3.ik_raw)), dtype='S14')
    ik = np.load(os.path.join(POP, 'pc_ik14.npy'), mmap_mode='r')
    found = set()
    CH = 10_000_000
    for s in range(0, len(ik), CH):
        ch = np.asarray(ik[s:min(s + CH, len(ik))])
        h = np.isin(ch, want)
        if h.any():
            found |= {x.decode('ascii', 'ignore') for x in ch[h]}
    tier_raw = set(t3.ik_raw) & found
    tier_fwd = set(t3.ik_can) & found
    print('tier exact scan', len(ik), 'keys | RAW', len(tier_raw), 'FWD', len(tier_fwd),
          f'{time.time()-t0:.0f}s', flush=True)

    # ---- 4. tier, canonical keys inside the DEPTH closest-by-mass structures
    jobs = list(zip(t3.key, t3.mass.astype(float), t3.ik_raw, t3.ik_can))
    tw = pd.DataFrame([r for r in pmap_guard(tier_job, jobs, chunk=30, timeout=600) if r])
    print('tier window median rows', float(tw.n_win.median()), '| REV', int(tw.rev.sum()),
          '| BOTH', int(tw.both.sum()), f'{time.time()-t0:.0f}s', flush=True)

    n = len(t3)
    out = dict(
        n_tims_class3=len(tim), n=n,
        n_key_changed=int(t3.key_changed.sum()),
        n_verbatim_smiles_in_pool=int(t3.smi.isin(pool_smi).sum()),
        pool=dict(n_rows=len(pm), raw=len(raw), fwd=len(fwd), rev_sample=len(rev),
                  rev_sample_size=len(sc), canon_agree_sample=sub_agree,
                  fwd_frac=len(fwd) / n),
        tier=dict(n_keys=int(len(ik)), raw=len(tier_raw), fwd=len(tier_fwd),
                  fwd_frac=len(tier_fwd) / n, rev=int(tw.rev.sum()), both=int(tw.both.sum()),
                  rev_frac=float(tw.rev.mean()), depth=DEPTH,
                  median_window=float(tw.n_win.median()),
                  median_canon=float(tw.n_canon.median())),
        examples_fwd=ex_fwd,
        rows=t3[['key', 'smi', 'smi_can', 'formula', 'formula_can', 'mass', 'ik_raw', 'ik_can',
                 'key_changed']].to_dict('records'),
        tw=tw[['key', 'n_win', 'n_canon', 'rev', 'both']].to_dict('records'),
    )
    json.dump(out, open(os.path.join(OUT, 'big_identity_canon.json'), 'w'), indent=2)
    print(json.dumps({k: v for k, v in out.items() if k not in ('rows', 'tw', 'examples_fwd')},
                     indent=1), flush=True)
    print('done', f'{time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
