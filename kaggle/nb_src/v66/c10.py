# v1 engine code (the 0.358 model's engine) + fe_v4; pool symlinks; spectrum cache from train.parquet
sys.path.insert(0, V4CODE)
os.makedirs('work', exist_ok=True)
for f in ['pool_meta.parquet', 'pool_fp.npy', 'pool_frag_off.npy', 'pool_frag_mass.npy', 'fp_bits.npy', 'train_structs.parquet', 'train_fp_sel.npy']:
    src = os.path.join(POOL_DIR, f)
    dst = f'work/{f}'
    if not os.path.exists(dst):
        os.symlink(src, dst)
if CFG['SIM'] and CFG['SIM_DETRAIN']:      # v66: hidden sim structures stop being "train structures" in the pool
    # (a real class-2 answer is never a library structure; a hidden-spectra library structure is a shortcut the
    # rankers can learn: in v65 sims the truth was the only such candidate in 76% of np molecules)
    _ts66 = pd.read_parquet(os.path.join(POOL_DIR, 'train_structs.parquet'), columns=['inchikey14', 'sid'])
    _hs66 = set(_ts66.sid[_ts66.inchikey14.isin(_hide)])
    _pm66 = pd.read_parquet(os.path.join(POOL_DIR, 'pool_meta.parquet'))
    _mk66 = _pm66.train_sid.isin(_hs66).values
    _pm66.loc[_mk66, 'train_sid'] = -1
    _pm66.loc[_mk66, 'src'] = 2
    os.remove('work/pool_meta.parquet')
    _pm66.to_parquet('work/pool_meta.parquet', index=False)
    print('v66 SIM_DETRAIN: pool rows turned into non-train structures', int(_mk66.sum()), 'of hidden sids', len(_hs66))
from casmi.build import build_spec_cache
build_spec_cache(os.path.join(COMP, 'train.parquet'), 'work')
import casmi; print('casmi from', casmi.__file__)
sys.path.insert(1, os.path.join(V4CODE, 'fe_v4'))
print(f'cache built {time.time()-T0:.0f}s')