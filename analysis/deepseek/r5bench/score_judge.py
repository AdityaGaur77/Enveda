"""R5_SWAPBENCH stage 1b: the 4 jnliang scorers on the v69-fair judge (secondary instrument).
Judge = work/out_v69-fair{0,1,2} rank_rows (shipped list = sub_rank); spectra = work/msgpt/sim{k}_test.parquet.
Only judge molecules with local spectra can be scored (~119/234).
Output: analysis/deepseek/r5bench/scores_jnliang4_judge.json + score rows with gl/ice/lib_max/truth/sub_rank.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r5bench_base as B  # noqa: E402
from score_jnliang import run_molecule, load_nets, DEV  # noqa: E402

import torch  # noqa: E402
import magma_v2_kit as _mk  # noqa: E402
import v6_phys_kit as _v6k  # noqa: E402
from rdkit import Chem as _Chem, RDLogger as _RDLogger  # noqa: E402
_RDLogger.DisableLog('rdApp.*')


def main():
    torch.set_num_threads(max(1, (os.cpu_count() or 8)))
    print('torch threads:', torch.get_num_threads(), flush=True)
    rk = pd.concat([pd.read_parquet(os.path.join(REPO, 'work', f'out_v69-fair{k}', 'rank_rows.parquet')).assign(shard=k)
                    for k in (0, 1, 2)])
    rk['mid'] = rk.mid.astype(str)
    spectra = {}
    for k in (0, 1, 2):
        sim = pd.read_parquet(os.path.join(REPO, 'work', 'msgpt', f'sim{k}_test.parquet'))
        for mid, g in sim.groupby(sim.molecule_id.astype(str)):
            spectra[mid] = g

    out_path = os.path.join(REPO, 'analysis', 'deepseek', 'r5bench', 'scores_jnliang4_judge.json')
    meta_path = os.path.join(REPO, 'analysis', 'deepseek', 'r5bench', 'judge_meta.parquet')
    done = {}
    if os.path.isfile(out_path):
        done = json.load(open(out_path, encoding='utf-8'))
        print('resume:', len(done), flush=True)

    C = dict(gcache={}, fcache={}, fcache255={}, fcache256={}, fcache191={}, elcache={}, ftcache={})
    C['dummy_g'] = _v6k.smiles_to_graph('C', max_atoms=96)
    formula, _key = B.chem()

    # candidate caches (shipped top-25 only)
    rk25 = rk[rk.sub_rank <= 25]
    for _s in pd.unique(rk25.smiles):
        _s = str(_s)
        if _s not in C['fcache']:
            _fi = _mk.enumerate_cleavage_v2(_s, return_masks=True)
            C['fcache'][_s] = _fi
            _mol = _Chem.MolFromSmiles(_s)
            if _fi is not None and _mol is not None:
                C['elcache'][_s] = np.array([_v6k.ELEM_MAP.get(a.GetAtomicNum(), 0) for a in _mol.GetAtoms()][:int(_fi['n_atoms'])], dtype=np.uint8)
            else:
                C['elcache'][_s] = np.zeros(1, dtype=np.uint8)
        if _s not in C['gcache']:
            C['gcache'][_s] = _v6k.smiles_to_graph(_s, max_atoms=96)
    print('caches:', len(C['gcache']), flush=True)

    nets = load_nets()

    mids = sorted(set(rk25.mid) - set(done))
    mids = [m for m in mids if m in spectra]
    print(f'{len(mids)} judge molecules with spectra to score', flush=True)
    meta_rows = []
    t_all = time.time()
    for i, mid in enumerate(mids):
        g = rk25[rk25.mid == mid].sort_values('sub_rank')
        cands = [str(s) for s in g.smiles]
        sp = spectra[mid]
        rows = []
        for r in sp.itertuples(index=False):
            rows.append(type('R', (), dict(
                precursor_mz=float(r.precursor_mz),
                ms2_mzs=list(_v6k.array_value(r.ms2_mzs).astype(np.float64)),
                ms2_normalized_intensities=list(_v6k.array_value(r.ms2_normalized_intensities).astype(np.float64)),
                adduct=str(getattr(r, 'adduct', '') or ''),
                ionization_mode=str(getattr(r, 'ionization_mode', '') or ''),
                collision_energy_ev=getattr(r, 'collision_energy_ev', None),
            ))())
        rows = rows[:32]
        try:
            out, _tm = run_molecule(mid, cands, rows, nets, C, formula)
        except Exception as ex:
            import traceback
            traceback.print_exc()
            out = {s: None for s in cands}
        done[mid] = out
        for r in g.itertuples(index=False):
            meta_rows.append(dict(mid=mid, smiles=str(r.smiles), key=str(r.key), formula=str(r.formula),
                                  sub_rank=int(r.sub_rank), is_truth=int(r.is_truth),
                                  gl=(None if pd.isna(r.gl_main) else float(r.gl_main)),
                                  ice=(None if pd.isna(r.ice) else float(r.ice)),
                                  lib_max=(None if pd.isna(r.lib_max) else float(r.lib_max))))
        if (i + 1) % 5 == 0 or i + 1 == len(mids):
            json.dump(done, open(out_path, 'w', encoding='utf-8'))
            pd.DataFrame(meta_rows).to_parquet(meta_path)
            print(f'[{i+1}/{len(mids)}] {time.time()-t_all:.0f}s', flush=True)
    json.dump(done, open(out_path, 'w', encoding='utf-8'))
    pd.DataFrame(meta_rows).to_parquet(meta_path)
    print('DONE', time.time() - t_all, flush=True)


if __name__ == '__main__':
    main()
