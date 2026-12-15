# SMOKE switch: commits (dummy test) run 12 molecules; the scoring rerun (hidden test) runs everything.
# v62 SIM mode (CFG['SIM'] = 1, idea A step 2): the test set is one shard of SIM_SET (cell c03s) built from train
# spectra; those structures (and their tautomer twins) are hidden from the library, except for the SIM_CLS1 share
# ("class 1": only the query spectra are removed, other spectra of the structure stay). Full run, never submit.
import pandas as pd, hashlib
_te = pd.read_parquet(os.path.join(COMP, 'test.parquet'), columns=['molecule_id', 'spectrum_id'])
_sig = hashlib.md5(','.join(sorted(_te.spectrum_id.astype(str))).encode()).hexdigest()
IS_RERUN = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or _sig != '654e030e4173780e945252b4a5adf70b'
SMOKE_N = 12
SIM_TRUTH = {}
SIM_ADDUCTS = {'[M+H]+', '[M-H]-', '[M+CH2O2-H]-', '[M+Na]+', '[M+NH4]+', '[M+K]+', '[M+Cl]-'}   # the visible test's
if CFG['SIM']:
    assert not os.getenv('KAGGLE_IS_COMPETITION_RERUN'), 'SIM mode must never be submitted'
    import pyarrow as pa, pyarrow.parquet as pq, zlib, numpy as np
    _t0 = time.time()
    SM = '/kaggle/working/sim_comp'; os.makedirs(SM, exist_ok=True)
    _sim = pd.DataFrame(SIM_SET, columns=['mid', 'ik', 'key', 'src', 'smiles'])
    _sim['cls1'] = [zlib.crc32(k.encode()) % 1000 < 1000 * CFG['SIM_CLS1'] for k in _sim.ik]
    if CFG['SIM_SRC']:                  # v69: only one source (e.g. 'np'); the other SIM_SET structures stay hidden
        _sim = _sim[_sim.src == CFG['SIM_SRC']].reset_index(drop=True)
    _sim['shard'] = np.arange(len(_sim)) % CFG['SIM_NSHARD']
    _src_of = dict(zip(_sim.ik, _sim.src))
    _trp = os.path.join(COMP, 'train.parquet')
    # pass 1: pick the query spectra of EVERY simulation molecule (same picks in every shard -> same library)
    _m = pq.read_table(_trp, columns=['inchikey14', 'ingest_lib', 'adduct', 'num_peaks']).to_pandas()
    _m['row'] = np.arange(len(_m))
    _c = _m[_m.inchikey14.isin(set(_sim.ik)) & _m.adduct.isin(SIM_ADDUCTS) & (_m.num_peaks >= 3)].copy()
    _s = _c.inchikey14.map(_src_of)
    _c = _c[np.where(_s == 'np', _c.ingest_lib == 'enveda-np-examples',
                     np.where(_s == 'e180', _c.ingest_lib == 'enveda-180', ~_c.ingest_lib.str.startswith('enveda')))]
    _c = _c.sample(frac=1.0, random_state=0)
    _c = pd.concat([_c.drop_duplicates(['inchikey14', 'adduct']), _c]).drop_duplicates('row')   # distinct adducts first
    _c = _c.groupby('inchikey14', sort=False).head(CFG['SIM_MAX_SPEC'])
    _qrow = set(_c.row.values)
    _hide = set(SIM_HIDE) - set(_sim.ik[_sim.cls1])                    # class 1: the structure stays in the library
    _drop = _m.inchikey14.isin(_hide).values | _m.row.isin(_qrow).values
    _mine = _sim[_sim.shard == CFG['SIM_SHARD']]
    _mid_of = dict(zip(_mine.ik, _mine.mid))
    _want = np.zeros(len(_m), bool); _want[_c.row[_c.inchikey14.isin(set(_mine.ik))].values] = True
    del _m
    # pass 2: stream train.parquet once -> library without the hidden rows + this shard's test rows
    _pf = pq.ParquetFile(_trp); _w = None; _q = []; _off = 0
    for _b in _pf.iter_batches(batch_size=100000):
        _n = _b.num_rows; _ix = np.arange(_off, _off + _n)
        _tb = pa.Table.from_batches([_b])
        if _w is None:
            _w = pq.ParquetWriter(os.path.join(SM, 'train.parquet'), _tb.schema)
        _w.write_table(_tb.filter(pa.array(~_drop[_off:_off + _n])))
        _sel = _want[_off:_off + _n]
        if _sel.any():
            _d = _tb.filter(pa.array(_sel)).to_pandas(); _d['row'] = _ix[_sel]; _q.append(_d)
        _off += _n
    _w.close()
    _q = pd.concat(_q, ignore_index=True)
    _q['molecule_id'] = _q.inchikey14.map(_mid_of)
    _q['spectrum_id'] = ['s_sim%07d' % r for r in _q.row]
    _cols = ['molecule_id', 'spectrum_id', 'ms2_mzs', 'ms2_normalized_intensities', 'base_peak_intensity', 'adduct',
             'ionization_mode', 'instrument_type', 'precursor_mz', 'collision_energy_orig', 'collision_energy_ev',
             'collision_energy_orig_units']
    _q.sort_values(['molecule_id', 'spectrum_id'])[_cols].reset_index(drop=True).to_parquet(os.path.join(SM, 'test.parquet'))
    _mids = sorted(_q.molecule_id.unique())
    pd.DataFrame(dict(molecule_id=_mids, smiles=';'.join(['CCO'] * 25))).to_csv(os.path.join(SM, 'sample_submission.csv'), index=False)
    _mine[_mine.mid.isin(set(_mids))].to_csv('/kaggle/working/sim_truth.csv', index=False)
    SIM_TRUTH = {r.mid: dict(key=r.key, src=r.src, cls1=bool(r.cls1)) for r in _mine.itertuples() if r.mid in set(_mids)}
    print('v62 SIM shard', CFG['SIM_SHARD'], '/', CFG['SIM_NSHARD'], '| molecules', len(_mids), 'of', len(_mine),
          '| spectra', len(_q), _q.adduct.value_counts().to_dict(), '| src', _mine.src.value_counts().to_dict(),
          '| class1', int(_mine.cls1.sum()), '| library rows', int((~_drop).sum()), 'of', len(_drop),
          f'| {time.time()-_t0:.0f}s')
    COMP = SM
    IS_RERUN = True
elif not IS_RERUN:
    SM = '/kaggle/working/smoke_comp'; os.makedirs(SM, exist_ok=True)
    _full = pd.read_parquet(os.path.join(COMP, 'test.parquet'))
    _keep = sorted(_full.molecule_id.unique())[:SMOKE_N]
    _full[_full.molecule_id.isin(_keep)].to_parquet(os.path.join(SM, 'test.parquet'))
    for _f in ['train.parquet', 'sample_submission.csv']:
        if not os.path.exists(os.path.join(SM, _f)):
            os.symlink(os.path.join(COMP, _f), os.path.join(SM, _f))
    COMP = SM
    ICE_BUDGET = 300
print('RERUN', IS_RERUN, '| sig', _sig, '| COMP', COMP, '| ICE_BUDGET', ICE_BUDGET)
