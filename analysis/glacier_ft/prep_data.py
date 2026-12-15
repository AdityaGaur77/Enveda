"""Build the GLACIER fine-tune data (local, CPU).

Outputs in work/glacier_ft_data (upload as the private Kaggle dataset ditygr/casmi26-glacier-ft-data):
  train_items.parquet : Enveda-180 timsTOF spectra (10 test adducts that exist there), cleaned peaks (top TOPPEAKS),
                        model adduct name, CE bucket, split (train / val by structure hash). Panel structures excluded.
  decoys.parquet      : per structure sid: same-formula decoy SMILES from the pool and PubChem (hard = highest
                        Morgan Tanimoto, rand = random others).
  panel_eval.json     : the 250 enveda-np-examples molecules: all their spectra (raw fields like test.parquet) and the
                        top same-formula PubChem candidates by the honest FPNet A+B score (truth always included).

python analysis/glacier_ft/prep_data.py [--quick]
"""
import os, sys, time, json, argparse, zlib
import numpy as np, pandas as pd

ROOT = r'C:/Users/adity/Downloads/Enveda'
OUT = f'{ROOT}/work/glacier_ft_data'
CACHE = f'{ROOT}/work/cache'
POOL = f'{ROOT}/ext/ahmedberatozer__casmi26-v2-pool'
PCT = f'{ROOT}/ext/ahmedberatozer__casmi26-pubchem-tier'
PANEL = f'{ROOT}/ext/dmitriigluzdov__casmi26-natural-product-panel-benchmark'
sys.path.insert(0, f'{ROOT}/ext/ahmedberatozer__casmi26-v4b-models/code')

# test adduct -> name in ms_pred.common.ion2onehot_pos / ion2mass
AD_MAP = {'[M+H]+': '[M+H]+', '[M+Na]+': '[M+Na]+', '[M+NH4]+': '[M+NH4]+', '[M+K]+': '[M+K]+',
          '[M-H2O+H]+': '[M-H2O+H]+', '[M-2H2O+H]+': '[M+H-2H2O]+', '[M-H]-': '[M-H]-',
          '[M+CH2O2-H]-': '[M+CHO2]-', '[M+Cl]-': '[M+Cl]-', '[M-H2O-H]-': '[M-H2O-H]-'}
CAP = {'[M+H]+': 150000, '[M-H]-': 80000}          # spectra per adduct (others: all)
PER_SID_AD = 2                                      # spectra per (structure, adduct), distinct CE first
TOPPEAKS = 128
N_HARD, N_RAND = 10, 6
PPM_PC, N_PC = 3.0, 48                              # PubChem window and sample size per structure
N_POOL = 200
MAX_HEAVY = 80
N_PANEL_CANDS = 30


def ce_bucket(ce):
    if not np.isfinite(ce):
        return np.nan
    return max(5.0, float(np.round(ce / 5.0) * 5.0))


# ------------------------------------------------------------------------------------------------ decoys -----
_W = {}


def _winit():
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    pm = pd.read_parquet(f'{POOL}/pool_meta.parquet', columns=['key', 'smiles', 'formula'])
    _W['pool_by_f'] = {f: idx for f, idx in pm.groupby('formula').indices.items()}
    _W['pool_key'] = pm.key.values
    _W['pool_smi'] = pm.smiles.values
    _W['pc_mass'] = np.load(f'{PCT}/pc_mass.npy', mmap_mode='r')
    _W['pc_off'] = np.load(f'{PCT}/pc_off.npy', mmap_mode='r')
    _W['pc_smi'] = np.load(f'{PCT}/pc_smiles.npy', mmap_mode='r')
    from rdkit.Chem import rdFingerprintGenerator
    _W['gen'] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def _decoys(job):
    from rdkit import Chem, DataStructs
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    sid, smi, formula, mass, key = job
    rng = np.random.default_rng(sid)
    gen = _W['gen']
    tm = Chem.MolFromSmiles(smi)
    if tm is None:
        return sid, [], [], 0, 0
    tfp = gen.GetFingerprint(tm)
    cands = []                                          # (smiles, from_pool)
    pidx = _W['pool_by_f'].get(formula)
    if pidx is not None:
        pidx = pidx[_W['pool_key'][pidx] != key]
        if len(pidx) > N_POOL:
            pidx = rng.choice(pidx, N_POOL, replace=False)
        cands += [(_W['pool_smi'][i], True) for i in pidx]
    pm = _W['pc_mass']
    lo = int(np.searchsorted(pm, mass * (1 - PPM_PC * 1e-6))); hi = int(np.searchsorted(pm, mass * (1 + PPM_PC * 1e-6)))
    n_pc = hi - lo
    if n_pc > 0:
        ids = rng.choice(np.arange(lo, hi), min(N_PC, n_pc), replace=False)
        o, s = _W['pc_off'], _W['pc_smi']
        cands += [(bytes(s[o[i]:o[i + 1]]).decode('ascii', 'ignore'), False) for i in ids]
    rows = []
    seen = set()
    for c, from_pool in cands:
        m = Chem.MolFromSmiles(c)
        if m is None:
            continue
        if not from_pool and CalcMolFormula(m) != formula:
            continue
        if m.GetNumHeavyAtoms() > 100:
            continue
        cs = Chem.MolToSmiles(m, isomericSmiles=False)
        if cs in seen:
            continue
        seen.add(cs)
        t = DataStructs.TanimotoSimilarity(tfp, gen.GetFingerprint(m))
        if t >= 0.999:                                  # same skeleton up to stereo / tautomer -> not a decoy
            continue
        rows.append((t, cs, m))
    rows.sort(key=lambda r: -r[0])
    hard, rest = rows[:N_HARD * 2], rows[N_HARD * 2:]
    rand = [rest[i] for i in rng.permutation(len(rest))[:N_RAND * 2]] if rest else []

    def keep(rs, n):                                    # drop the truth by InChIKey first block (tautomer variants)
        out = []
        for t, cs, m in rs:
            try:
                k = Chem.MolToInchiKey(m)[:14]
            except Exception:
                continue
            if k == key:
                continue
            out.append(cs)
            if len(out) >= n:
                break
        return out
    return sid, keep(hard, N_HARD), keep(rand, N_RAND), int(0 if pidx is None else len(pidx)), int(n_pc)


# ------------------------------------------------------------------------------------------------- main -------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true', help='2,000 structures only (timing check)')
    ap.add_argument('--procs', type=int, default=7)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    from casmi.build import LIB_IX
    meta = pd.read_parquet(f'{CACHE}/spec_meta.parquet')
    meta['row'] = np.arange(len(meta))
    st = pd.read_parquet(f'{CACHE}/train_structs.parquet', columns=['inchikey14', 'smiles', 'formula', 'mass', 'n_heavy', 'sid'])
    st = st.set_index('sid', drop=False)
    panel = pd.read_parquet(f'{PANEL}/panel.parquet')
    panel_keys = set(panel.molecule)
    panel_sids = set(st.sid[st.inchikey14.isin(panel_keys)])
    print('panel molecules', len(panel_keys), 'panel sids in train', len(panel_sids), flush=True)

    # ---- training spectra
    ev = LIB_IX['enveda-180']
    m = meta[(meta.lib == ev) & meta.adduct.isin(list(AD_MAP)) & (meta.n_clean >= 5) & (meta.sid >= 0)
             & ~meta.sid.isin(panel_sids)].copy()
    m = m[(m.precursor_error_ppm.abs() <= 10) | m.precursor_error_ppm.isna()]
    m = m[(m.base_peak_intensity >= 1000) | m.base_peak_intensity.isna()]
    m = m[m.sid.map(st.n_heavy) <= MAX_HEAVY]
    m['ce'] = [ce_bucket(x) for x in m.ce_mean.values]
    m = m.sample(frac=1.0, random_state=0)
    m = pd.concat([m.drop_duplicates(['sid', 'adduct', 'ce']), m]).drop_duplicates('row')   # distinct CE first
    m = m.groupby(['sid', 'adduct'], sort=False).head(PER_SID_AD)
    parts = []
    for ad, g in m.groupby('adduct'):
        parts.append(g.head(CAP.get(ad, len(g))))
    m = pd.concat(parts)
    if a.quick:
        keep = pd.Series(m.sid.unique()).sample(2000, random_state=0)
        m = m[m.sid.isin(set(keep))]
    m['split'] = np.where([zlib.crc32(str(s).encode()) % 100 == 0 for s in m.sid.values], 'val', 'train')
    print('training spectra', len(m), 'structures', m.sid.nunique(), m.adduct.value_counts().to_dict(),
          f'{time.time() - t0:.0f}s', flush=True)

    off = np.load(f'{CACHE}/spec_off.npy', mmap_mode='r')
    mzs = np.load(f'{CACHE}/spec_mz.npy', mmap_mode='r'); its = np.load(f'{CACHE}/spec_it.npy', mmap_mode='r')
    rows = np.sort(m.row.values)
    m = m.set_index('row').loc[rows].reset_index()

    def peaks(r):
        mz = np.asarray(mzs[off[r]:off[r + 1]], np.float32); it = np.asarray(its[off[r]:off[r + 1]], np.float32)
        if len(mz) > TOPPEAKS:
            o = np.argsort(-it, kind='stable')[:TOPPEAKS]; o.sort(); mz, it = mz[o], it[o]
        return mz, it / max(float(it.max()), 1e-12)
    pk = [peaks(r) for r in m.row.values]
    out = pd.DataFrame(dict(row=m.row.values, sid=m.sid.values, smiles=m.sid.map(st.smiles).values,
                            adduct=m.adduct.map(AD_MAP).values, adduct_orig=m.adduct.values, ce=m.ce.values,
                            ce_n=m.ce_n.values, prec=m.precursor_mz.values, split=m.split.values,
                            mz=[p[0] for p in pk], it=[p[1] for p in pk]))
    out.to_parquet(f'{OUT}/train_items.parquet', index=False)
    print('wrote train_items', len(out), f'{time.time() - t0:.0f}s', flush=True)

    # ---- decoys
    sids = np.unique(out.sid.values)
    jobs = [(int(s), st.smiles[s], st.formula[s], float(st.mass[s]), st.inchikey14[s]) for s in sids]
    from multiprocessing import Pool
    res = []
    with Pool(a.procs, initializer=_winit) as p:
        for n, r in enumerate(p.imap_unordered(_decoys, jobs, chunksize=64)):
            res.append(r)
            if n % 10000 == 0:
                print('decoys', n, len(jobs), f'{time.time() - t0:.0f}s', flush=True)
    dec = pd.DataFrame(res, columns=['sid', 'hard', 'rand', 'n_pool', 'n_pc'])
    dec.to_parquet(f'{OUT}/decoys.parquet', index=False)
    nd = dec.hard.map(len) + dec.rand.map(len)
    print('decoys: structures', len(dec), 'mean decoys', round(nd.mean(), 2), 'with >= 4 decoys', round((nd >= 4).mean(), 3),
          f'{time.time() - t0:.0f}s', flush=True)
    if not a.quick:
        build_panel(meta, st, panel, LIB_IX)
    print('done', f'{time.time() - t0:.0f}s')


def build_panel(meta, st, panel, LIB_IX):
    """panel_eval.json: spectra in the test.parquet field layout + top same-formula PubChem candidates by FPNet A+B."""
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog('rdApp.*')
    t = pq.read_table(f'{ROOT}/data/train.parquet', columns=['inchikey14', 'ingest_lib', 'adduct', 'ionization_mode',
                      'instrument_type', 'precursor_mz', 'collision_energy_ev', 'collision_energy_orig',
                      'collision_energy_orig_units', 'ms2_mzs', 'ms2_normalized_intensities'],
                      filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas()
    assert len(t) == int((meta.lib == LIB_IX['enveda-np-examples']).sum()), len(t)
    pc = pd.read_parquet(f'{PANEL}/pubchem_candidates.parquet',
                         columns=['molecule', 'tier_row', 'fpnet_score', 'connectivity', 'is_truth', 'in_pool'])
    pc = pc[np.isfinite(pc.fpnet_score)]
    o = np.load(f'{PCT}/pc_off.npy', mmap_mode='r'); s = np.load(f'{PCT}/pc_smiles.npy', mmap_mode='r')
    k2 = st.drop_duplicates('inchikey14').set_index('inchikey14')
    items = []
    for mol in panel.molecule:
        if mol not in k2.index:
            continue
        tsmi, tform = k2.smiles[mol], k2.formula[mol]
        g = pc[pc.molecule == mol].sort_values('fpnet_score', ascending=False)
        cands, seen = [], set()
        for r in g.itertuples():
            if len(cands) >= N_PANEL_CANDS and not r.is_truth:
                continue
            if r.connectivity in seen:
                continue
            smi = bytes(s[o[r.tier_row]:o[r.tier_row + 1]]).decode('ascii', 'ignore')
            mm = Chem.MolFromSmiles(smi)
            if mm is None or CalcMolFormula(mm) != tform:
                continue
            seen.add(r.connectivity)
            cands.append(dict(smiles=smi, key=r.connectivity, fp=float(r.fpnet_score), truth=bool(r.is_truth)))
            if len(cands) >= N_PANEL_CANDS and any(c['truth'] for c in cands):
                break
        if not any(c['truth'] for c in cands):
            cands.append(dict(smiles=tsmi, key=mol, fp=float('nan'), truth=True))
        sp = []
        for r in t[t.inchikey14 == mol].itertuples():
            ce = r.collision_energy_ev
            sp.append(dict(mz=[float(x) for x in r.ms2_mzs], it=[float(x) for x in r.ms2_normalized_intensities],
                           prec=float(r.precursor_mz), adduct=r.adduct, mode=r.ionization_mode,
                           instrument=r.instrument_type, ce_ev=[float(x) for x in ce] if ce is not None else [],
                           ce_orig=str(r.collision_energy_orig), ce_units=str(r.collision_energy_orig_units)))
        items.append(dict(mid=mol, truth_smiles=tsmi, formula=tform, cands=cands, spectra=sp))
    with open(f'{OUT}/panel_eval.json', 'w') as f:
        json.dump(items, f)
    nc = [len(i['cands']) for i in items]
    print('panel_eval molecules', len(items), 'cands mean', round(float(np.mean(nc)), 1),
          'single-candidate', sum(n < 2 for n in nc), 'spectra', sum(len(i['spectra']) for i in items), flush=True)


if __name__ == '__main__':
    main()
