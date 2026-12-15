"""R5_SWAPBENCH stage 1c: on-demand ICEBERG scoring for the 6/6-unanimity arm.

The 6/6 arm needs ICE scores only on molecules the cheaper signals already flag:
GL-covered AND 4/4-neural-agreed challengers exist. This stage runs the local ICEBERG
runner (ext/ahmedberatozer__casmi26-iceberg, ice_runner.py, --device cpu) over just those
molecules' ice_candidates sets, writes scores_ice_fired.json, and prints the per-molecule cost.
"""
import json
import math
import os
import sys
import time

import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'ext', 'ahmedberatozer__casmi26-iceberg'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r5bench_base as B  # noqa: E402
from fuse import build_ice_input, ice_candidates, run_ice  # noqa: E402  (iceberg pkg)

OUT = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(REPO, 'ext', 'ahmedberatozer__casmi26-iceberg')


def main():
    pairs = pd.read_parquet(os.path.join(OUT, 'pairs_npc.parquet'))
    mols = pd.read_parquet(os.path.join(OUT, 'mols_npc.parquet'))
    mols = mols[mols.eligible == True]  # noqa: E712

    # 6/6 universe: the 4/4 arm on covered lists needs ICE scores for every GL-covered molecule that
    # has a 4/4-agreed challenger (ICE may disagree where GL agrees and vice versa). Guard never
    # applies to covered lists (deployed arm b had none).
    fired = set(pairs[pairs.n_agree == 4].mid)
    cov = set(mols[mols.has_gl == True].mid)  # noqa: E712
    targets = sorted(fired & cov)
    print(f'{len(targets)} GL-covered 4/4 molecules to ICE-score', flush=True)

    bench = B.load_bench()
    bench_by_mid = {m['mid']: m for m in bench}

    # build ice input items: candidates = ice_candidates over the baseline top-25 (same-formula groups)
    lists_path = os.path.join(OUT, 'lists_npc.json')
    lists = json.load(open(lists_path, encoding='utf-8'))
    cands_by_mid = {}
    for mid in targets:
        smis = lists[mid]['top25']
        forms = [B.chem()[0](s) for s in smis]
        ic = ice_candidates(smis, forms, top_n=25)
        if ic:
            cands_by_mid[mid] = ic
    print(f'{len(cands_by_mid)} molecules with same-formula candidate groups', flush=True)

    import pandas as _pd
    rows = []
    for mid in cands_by_mid:
        for sp in bench_by_mid[mid]['spectra']:
            rows.append(dict(molecule_id=mid,
                             ms2_mzs=[float(x) for x in sp['mz']],
                             ms2_normalized_intensities=[float(x) for x in sp['it']],
                             precursor_mz=float(sp['prec']),
                             adduct=str(sp.get('adduct') or ''),
                             ionization_mode=str(sp.get('mode') or ''),
                             instrument_type=str(sp.get('instrument') or ''),
                             collision_energy_ev=sp.get('ce_ev'),
                             collision_energy_orig=None, collision_energy_orig_units=None))
    test_df = _pd.DataFrame(rows)
    items = build_ice_input(test_df, cands_by_mid, covered_only=False)
    out_path = os.path.join(OUT, 'scores_ice_fired.json')
    t0 = time.time()
    res = run_ice(PKG, items, workdir=os.path.join(OUT, 'ice_work'), device='cpu',
                  budget_s=float(os.environ.get('ICE_BUDGET_S', '7200')), site=os.path.join(OUT, 'ice_site'))
    n_scored = sum(1 for v in res.values() if isinstance(v, dict) and any(x is not None for x in v.values()))
    json.dump(res, open(out_path, 'w', encoding='utf-8'))
    print(f'ICE done in {time.time()-t0:.0f}s | {n_scored}/{len(cands_by_mid)} mols scored -> {out_path}', flush=True)


if __name__ == '__main__':
    main()
