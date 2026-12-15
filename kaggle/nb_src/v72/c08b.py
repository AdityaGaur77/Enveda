# v32 clean pool channel: pool window (train U COCONUT, +-10 ppm) ranked by z(f.z of FPNet A+B) + POOLCH_POP_LAM * popularity.
# Same models and prior as the PubChem-only channel, so it carries no leakage from the engine-1 feature resources.
POOLCH = {}
if CFG['POOLCH_BETA'] > 0 or CFG['FINAL_SOURCE'] == 'poolch':
    POOL_RUNNER = r'''
import os, sys, json, time
import numpy as np, pandas as pd
if __name__ == '__main__':
    V3CODE, V3MOD, POOL_DIR, POP_DIR, TEST, OUT, POP_LAM = sys.argv[1:8]
    POP_LAM = float(POP_LAM)
    sys.path.insert(0, V3CODE); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import torch, glob
    import probe_core2 as pc
    from casmi import fpnet, chem
    T0 = time.time()
    models = sorted(glob.glob(os.path.join(V3MOD, 'fpnet_*.pt')))
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    bank = fpnet.ModelBank(models, device=dev)
    nbits = len(np.load(os.path.join(POOL_DIR, 'fp_bits.npy')))
    meta = pd.read_parquet(os.path.join(POOL_DIR, 'pool_meta.parquet'), columns=['key', 'smiles', 'mass'])
    pmass = meta.mass.values.astype(np.float64); pkey = meta.key.values; psmi = meta.smiles.values
    pfp = np.load(os.path.join(POOL_DIR, 'pool_fp.npy'), mmap_mode='r')
    pop = np.load(os.path.join(POP_DIR, 'pool_lsid.npy')).astype(np.float64) + np.load(os.path.join(POP_DIR, 'pool_lpmid.npy')).astype(np.float64)
    te = pd.read_parquet(TEST)
    te['nm'] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
    res = {}
    for mid, sub in te.groupby('molecule_id', sort=False):
        nms = sub.nm.values[np.isfinite(sub.nm.values)]
        if not len(nms):
            continue
        target = float(np.median(nms))
        spectra = []
        for r in sub.itertuples():
            ce = r.collision_energy_ev
            ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
            spectra.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                                mode=1 if r.ionization_mode == 'positive' else -1, adduct=r.adduct,
                                prec=float(r.precursor_mz), ce=float(ce_arr.mean()) if len(ce_arr) else np.nan,
                                ce_n=int(len(ce_arr)) if len(ce_arr) else 1))
        try:
            z = pc.molecule_logits(bank, spectra[:16])
        except Exception as e:
            print('ERROR logits', mid, repr(e), flush=True); z = None
        if z is None:
            continue
        a = b = 0
        for ppm in (10.0, 30.0):
            tol = target * ppm * 1e-6
            a = np.searchsorted(pmass, target - tol, 'left'); b = np.searchsorted(pmass, target + tol, 'right')
            if b > a:
                break
        if b <= a:
            continue
        F = np.unpackbits(np.asarray(pfp[a:b]), axis=1)[:, :nbits].astype(np.float64)
        fz = F @ z.astype(np.float64)
        s = (fz - fz.mean()) / (fz.std() + 1e-9) + POP_LAM * pop[a:b]
        out_s, out_k, seen = [], [], set()
        for j in np.argsort(-s, kind='stable'):
            k = pkey[a + j]
            if k in seen:
                continue
            seen.add(k); out_s.append(psmi[a + j]); out_k.append(k)
            if len(out_s) >= 40:
                break
        res[str(mid)] = dict(smiles=out_s, keys=out_k)
    json.dump(res, open(OUT, 'w'))
    print('pool channel done', len(res), f'{time.time()-T0:.0f}s', flush=True)
'''
    open('/kaggle/working/pool_runner.py', 'w').write(POOL_RUNNER)
    try:
        rr = subprocess.run([sys.executable, '/kaggle/working/pool_runner.py', V3CODE, V3MOD, POOL_DIR,
                             os.environ['CASMI_POP_DIR'], os.path.join(COMP, 'test.parquet'),
                             '/kaggle/working/pool_lists.json', str(CFG['POOLCH_POP_LAM'])],
                            capture_output=True, text=True, timeout=3600)
        print(rr.stdout[-1500:]); print(rr.stderr[-1500:])
        POOLCH = json.load(open('/kaggle/working/pool_lists.json'))
    except Exception as e:
        print('POOL CHANNEL FAILED:', repr(e))
print('pool channel lists', len(POOLCH), f'{time.time()-T0:.0f}s')
