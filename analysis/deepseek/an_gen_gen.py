"""AN_GEN generation: one-step derivatives of the 5 spectral anchors, mass-filtered to the query window.

Per big_depth bench query (100 held-out timsTOF class-3 truths):
  anchors  = top-5 library neighbours by modified cosine (deployed retrieval, truth's own key excluded;
             warm = analog_var_neighbors_2ad.parquet, cold = an_cold_enveda, colder = an_cold2)
  target   = the truth's neutral exact mass (the bench's +/-10 ppm window, same as the tier window)
  per anchor: delta = target - mass(anchor); products = graft.graft(anchor, delta, sublib, tol=10 ppm)
              (+ graft_iso when |delta| <= tol, i.e. the anchor already sits in the window)
  every (query, product, anchor) pair is kept; the vote score is computed later in an_gen_bench.py.

Output: analysis/deepseek/work/an_gen_products_<scenario>.parquet
Run: py -3.14 -X utf8 analysis/deepseek/an_gen_gen.py --scenario warm
     py -3.14 -X utf8 analysis/deepseek/an_gen_gen.py --scenario cold
     py -3.14 -X utf8 analysis/deepseek/an_gen_gen.py --scenario colder
"""
import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
W = ROOT / 'analysis/deepseek/work'
GRAFT = ROOT / 'analysis/graft'
NB_FILES = {'warm': 'analog_var_neighbors_2ad.parquet',
            'cold': 'an_cold_enveda_neighbors.parquet',
            'colder': 'an_cold2_neighbors.parquet'}
KEEP = 5          # the deployed _NNET_LIB_K = 5
TOP_PER_SITE = 6  # the closed graft line's setting (gen_graft.py --top 6)
MAX_PRODUCTS = 300
PPM = 10.0        # the deployed analog-cell window

_G = {}


def _init():
    import sys
    sys.path.insert(0, str(GRAFT))
    import graft as GR
    _G['GR'] = GR
    _G['lib'] = GR.SubLib(ROOT / 'work/graft/sublib.parquet', cmin=3)
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    _G['Chem'] = Chem
    _G['ExactMolWt'] = ExactMolWt


def canon(smi):
    Chem = _G['Chem']
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None, None
    Chem.RemoveStereochemistry(m)
    try:
        from rdkit.Chem.Descriptors import ExactMolWt
        return Chem.MolToSmiles(m), ExactMolWt(m)
    except Exception:
        return None, None


def job(task):
    t0 = time.time()
    key, target, anchors = task
    GR, lib, Chem = _G['GR'], _G['lib'], _G['Chem']
    tol = target * PPM * 1e-6
    rows, t_gen = [], 0.0
    for prank, a_smi, modcos, delta_col in anchors:
        a_can, a_mass = canon(a_smi)
        if a_can is None:
            continue
        delta = target - a_mass
        t1 = time.time()
        try:
            prods = GR.graft(a_can, delta, lib, tol=tol, top_per_site=TOP_PER_SITE,
                             max_products=MAX_PRODUCTS)
            if abs(delta) <= tol:
                have = {p[0] for p in prods}
                prods = sorted(prods + [x for x in GR.graft_iso(a_can, lib)
                                        if x[0] not in have], key=lambda x: -x[1])[:MAX_PRODUCTS]
        except Exception:
            prods = []
        t_gen += time.time() - t1
        for smi, sc, edit in prods:
            p_can, p_mass = canon(smi)
            if p_can is None:
                continue
            if abs(p_mass - target) > tol:      # enforce the deployed window on the final product
                continue
            rows.append(dict(key=key, psmi=p_can, mass=p_mass, ppm=(p_mass - target) / target * 1e6,
                             prank=prank, modcos=float(modcos), edit=edit, gscore=float(sc)))
    return rows, time.time() - t0, t_gen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenario', default='warm', choices=list(NB_FILES))
    ap.add_argument('--procs', type=int, default=12)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()

    pop = pd.read_parquet(W / 'big_depth_population.parquet')
    mass = dict(zip(pop.key.astype(str), pop.mass.astype(float)))
    nb = pd.read_parquet(W / NB_FILES[a.scenario])
    nb = nb.sort_values(['key', 'prank'])
    anchors = {}
    for r in nb.itertuples(index=False):
        anchors.setdefault(str(r.key), []).append((int(r.prank), str(r.smiles), float(r.modcos),
                                                   float(r.delta)))
    anchors = {k: v[:KEEP] for k, v in anchors.items()}

    tasks = [(str(r.key), float(r.mass), anchors.get(str(r.key), []))
             for r in pop.itertuples(index=False)]
    n_no_anchor = sum(1 for t in tasks if not t[2])
    if a.limit:
        tasks = tasks[:a.limit]
    print(f'scenario {a.scenario}: tasks {len(tasks)} (no-anchor {n_no_anchor}), '
          f'procs {a.procs}, top_per_site {TOP_PER_SITE}, max_products {MAX_PRODUCTS}', flush=True)

    t0 = time.time()
    all_rows, walls, gens = [], [], []
    with Pool(a.procs, initializer=_init) as P:
        for i, (rows, wall, tgen) in enumerate(P.imap_unordered(job, tasks, chunksize=1)):
            all_rows += rows
            walls.append(wall)
            gens.append(tgen)
            if (i + 1) % 20 == 0:
                print(f'{i + 1}/{len(tasks)} products {len(all_rows)} wall {time.time() - t0:.0f}s', flush=True)

    df = pd.DataFrame(all_rows)
    out = W / f'an_gen_products_{a.scenario}.parquet'
    df.to_parquet(out, index=False)
    import numpy as np
    per_q = df.groupby('key').psmi.nunique() if len(df) else pd.Series(dtype=int)
    print('\nrows', len(df), 'unique (query,product) pairs', len(df.drop_duplicates(['key', 'psmi'])) if len(df) else 0)
    print('queries with >=1 product:', per_q.size, '/', len(tasks))
    print('products/query: p50', float(per_q.median()) if len(per_q) else 0,
          'p90', float(per_q.quantile(.9)) if len(per_q) else 0, 'max', int(per_q.max()) if len(per_q) else 0)
    print('gen seconds/task: p50', round(float(np.median(gens)), 2), 'p90', round(float(np.quantile(gens, .9)), 2),
          'total', round(float(sum(gens)), 1))
    print('wall', round(time.time() - t0, 1), 's ->', out)


if __name__ == '__main__':
    main()
