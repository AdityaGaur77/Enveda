"""Synthetic training spectra for the neural scorer: stock GLACIER (MassSpecGym-trained, no NIST) predicts MS/MS for every
molecule of a structure list, at a few adducts x collision energies ("MIST 4M-aug" recipe, arXiv 2606.19624: plain MIST
Hit@1 9.6 -> 40.3 with GLACIER spectra of 3.9M molecules). Output parquet parts have the columns the sanpier kit's
prepare.py reads as cfg['external_paths'] (smiles, ms2_mzs, ms2_normalized_intensities, precursor_mz, adduct,
ionization_mode, collision_energy_ev).

python analysis/synth/sim_glacier.py --mols MOLS.parquet --out DIR [--device cuda] [--limit N]
  MOLS.parquet: column 'smiles' (e.g. analysis/synth/make_mols.py output). Resumable: finished parts are skipped.
  -> DIR/part_00000.parquet, ...   (one row per molecule x adduct x CE that GLACIER predicted)
"""
import argparse
import os
import sys
import tempfile
import time
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SHIFT = {'[M+H]+': 1.007276, '[M+Na]+': 22.989218}     # GLACIER is trained on positive mode only
T0 = time.time()


def log(*a):
    print(f'[{time.time() - T0:7.0f}s]', *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mols', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--pkg', default=f'{ROOT}/ext/ahmedberatozer__casmi26-glacier', help='GLACIER package (gl_runner.py, src, ckpt)')
    ap.add_argument('--ckpt', default=None, help='default: <pkg>/ckpt/glacier.pt (stock)')
    ap.add_argument('--instr', default='QTOF')
    ap.add_argument('--adducts', default='[M+H]+,[M+Na]+')
    ap.add_argument('--ces', default='20,40,60')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--chunk', type=int, default=5000, help='molecules per output part')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--site', default='none', help="'none' = packages already installed; else a dir that gl_runner fills "
                    'offline from the casmi26-iceberg wheels (Kaggle)')
    ap.add_argument('--shard', default='0/1', help='k/n: this process takes parts k, k+n, ... (one process per GPU)')
    ap.add_argument('--hours', type=float, default=0, help='start no new part after this many hours (0 = no limit)')
    ap.add_argument('--setup-only', action='store_true', help='install the site and exit (run once before the shards)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    sys.path.insert(0, a.pkg)
    import gl_runner as GR
    GR.setup_env(types.SimpleNamespace(pkg=a.pkg, site=a.site, wheels=None, any_rdkit=True), log)
    if a.setup_only:
        log('site ready'); return
    k, n = (int(x) for x in a.shard.split('/'))
    import pandas as pd
    import torch
    import ms_pred.common.chem_utils as cu
    cu.user_cache_dir = lambda name, *x, **k: os.path.join(tempfile.gettempdir(), 'ice_ms_pred_cache', name)
    from ms_pred.glacier import joint_model as GJM
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt
    RDLogger.DisableLog('rdApp.*')

    c = torch.load(a.ckpt or f'{a.pkg}/ckpt/glacier.pt', map_location='cpu', weights_only=True)
    sd = c['state_dict']
    hp = {k: v for k, v in dict(c['hyper_parameters']).items() if not str(k).startswith('_')}
    GR._align_onehot_tables(sd)
    model = GJM.JointModel(**hp)
    model.load_state_dict(sd, strict=True)
    model._predict_prepared = True
    model = model.eval().to(a.device)
    P = GR.Predictor(model, a.device, a.bs, log)

    adducts = a.adducts.split(','); ces = [float(x) for x in a.ces.split(',')]
    assert all(x in SHIFT for x in adducts), adducts
    smis = pd.read_parquet(a.mols, columns=['smiles']).smiles.astype(str).tolist()
    if a.limit:
        smis = smis[:a.limit]
    log('molecules', len(smis), '| adducts', adducts, '| CE', ces, '| device', a.device)
    n_rows = 0
    for p0 in range(0, len(smis), a.chunk):
        f = f'{a.out}/part_{p0 // a.chunk:05d}.parquet'
        if (p0 // a.chunk) % n != k or os.path.exists(f):
            continue
        if a.hours and time.time() - T0 > 3600 * a.hours:
            log(f'time budget {a.hours} h reached: stopping before part {p0 // a.chunk}'); break
        part = [s for s in smis[p0:p0 + a.chunk] if GR.smiles_ok(s)[0]]
        jobs = {(s, ad, a.instr, ce) for s in part for ad in adducts for ce in ces}
        with torch.no_grad():
            P.predict(jobs, float('inf'))
        rows = []
        for s in part:
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            mass = ExactMolWt(m)
            for ad in adducts:
                for ce in ces:
                    pr = P.cache.get((s, ad, a.instr, ce))
                    if pr is None or len(pr[0]) < 3:
                        continue
                    mz, it = pr
                    rows.append(dict(smiles=s, ms2_mzs=mz.astype(np.float32), ms2_normalized_intensities=(it / it.max()).astype(np.float32),
                                     precursor_mz=mass + SHIFT[ad], adduct=ad, ionization_mode='positive',
                                     collision_energy_ev=[ce], instrument_type='glacier-sim', spectrum_id=f'sim:{ad}:{ce:g}:{s}'))
        tmp = f + '.tmp'
        pd.DataFrame(rows).to_parquet(tmp, index=False)
        os.replace(tmp, f)
        n_rows += len(rows)
        P.cache.clear(); P.pcache.clear()
        log(f'part {p0 // a.chunk} | molecules {p0 + len(part)}/{len(smis)} | spectra {len(rows)} (total {n_rows}) | '
            f'fail {P.n_fail}/{P.n_pred}')
    log('done', n_rows, 'spectra')


if __name__ == '__main__':
    main()
