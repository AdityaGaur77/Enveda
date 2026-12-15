"""graft panel test 2 (250 enveda-np-examples, all hidden from the measured library, union of measured + simulated
parents, 10 + 10): deploy-fidelity and novelty stress tests.

Variants
  exact5    target mass = exact mass of the truth, 5 ppm           (= panel_test.py 'union', reference)
  prec5     target mass = precursor m/z minus the adduct mass (median over the query spectra), 5 ppm
  prec10    same, 10 ppm
  nov85 / nov70 / nov55   exact5, but every parent with Morgan Tanimoto >= 0.85 / 0.70 / 0.55 to the truth is removed
            BEFORE the top 10 + 10 are taken (simulates a truth whose close analogs are unknown = a more novel molecule)
Rule (6 parents): top product by (n_parents, parent score); 'fire' = n_parents >= 3 and gscore >= 4.
Reported per variant: reach under caps (20 parents), right / wrong-new / wrong-in-pool rank-1 shares, truth in top 3.

fiora_venv python -I -X utf8 analysis/graft/panel_test2.py [--procs 10]
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = 'C:/Users/adity/Downloads/Enveda'
OUT = f'{ROOT}/work/graft'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_graft as GG  # noqa: E402
import panel_test as PT  # noqa: E402

ADD = {'[M+H]+': 1.007276, '[M+NH4]+': 18.033823, '[M+Na]+': 22.989218, '[M+K]+': 38.963158, '[M-H2O+H]+': 1.007276 - 18.010565,
       '[M-2H2O+H]+': 1.007276 - 36.021130, '[M-H]-': -1.007276, '[M+Cl]-': 34.969402, '[M+CH2O2-H]-': 44.998201,
       '[M-H2O-H]-': -1.007276 - 18.010565}


def _init2(ppm):
    GG._init(3, 6)
    GG.PPM = ppm


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--procs', type=int, default=10)
    a = ap.parse_args()
    t0 = time.time()
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.Descriptors import ExactMolWt
    RDLogger.DisableLog('rdApp.*')
    T = PT.load_panel()
    mol = T.drop_duplicates('inchikey14').set_index('inchikey14').normalized_smiles
    mids = list(mol.index)
    Q = PT.queries(T)
    with Pool(a.procs) as pool:
        truth_tkey = dict(zip(mids, [x[1] for x in pool.map(PT._tk_job, [mol[m] for m in mids])]))
    meas = PT.retrieve_measured(Q, set(mids))['hidden']
    sim = PT.retrieve_sim(Q, truth_tkey)
    print('retrieval done', f'{time.time() - t0:.0f}s', flush=True)
    allp = pd.concat([meas, sim]).psmiles.unique().tolist()
    with Pool(a.procs) as pool:
        ptk = dict(pool.map(PT._tk_job, allp, chunksize=64))
    P = pd.read_parquet(f'{ROOT}/ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet', columns=['key', 'smiles', 'mass'])
    pk, psm, pm = P.key.values, P.smiles.values, P.mass.values
    exact = {m: ExactMolWt(Chem.MolFromSmiles(mol[m])) for m in mids}
    Q['neutral'] = Q.prec - Q.adduct.map(ADD)
    prec = Q.groupby('mid').neutral.median().to_dict()
    err = np.array([(prec[m] - exact[m]) / exact[m] * 1e6 for m in mids if m in prec])
    print('precursor-derived mass error ppm: median', np.median(err).round(2), 'p5', np.percentile(err, 5).round(2), 'p95',
          np.percentile(err, 95).round(2), '|err| > 5 ppm', (np.abs(err) > 5).mean().round(3), '> 10 ppm', (np.abs(err) > 10).mean().round(3),
          flush=True)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    tfp = {m: gen.GetFingerprint(Chem.MolFromSmiles(mol[m])) for m in mids}

    def prep_parents(R):
        R = R[[ptk.get(s, '') != truth_tkey[m] for m, s in zip(R.mid, R.psmiles)]].copy()
        R['ptk'] = [ptk.get(s, '') for s in R.psmiles]
        R['tani'] = [DataStructs.TanimotoSimilarity(gen.GetFingerprint(Chem.MolFromSmiles(s)), tfp[m]) for m, s in zip(R.mid, R.psmiles)]
        return R.sort_values(['mid', 'modcos'], ascending=[True, False]).drop_duplicates(['mid', 'ptk'])

    MEAS, SIM = prep_parents(meas), prep_parents(sim)

    def union(nov):
        parts = []
        for j, R in enumerate((MEAS, SIM)):
            R = R[R.tani < nov].copy()
            R['r'] = R.groupby('mid').cumcount() + 1
            R = R[R.r <= 10]
            parts.append(R.assign(prank=2 * R.r - 1 + j))
        u = pd.concat(parts).sort_values(['mid', 'prank']).drop_duplicates(['mid', 'ptk'])
        u['prank'] = u.groupby('mid').cumcount() + 1
        return u

    VAR = [('exact5', exact, 5.0, 9.0), ('prec5', prec, 5.0, 9.0), ('prec10', prec, 10.0, 9.0),
           ('nov85', exact, 5.0, 0.85), ('nov70', exact, 5.0, 0.70), ('nov55', exact, 5.0, 0.55)]
    report = {}
    for name, mass, ppm, nov in VAR:
        R = union(nov)
        Rg = {m: list(zip(g.prank, g.psmiles, g.modcos)) for m, g in R.groupby('mid')}
        jobs = []
        for m in mids:
            if m not in Rg or m not in mass:
                continue
            lo, hi = np.searchsorted(pm, [mass[m] * (1 - 1e-5), mass[m] * (1 + 1e-5)])
            jobs.append((m, mass[m], mol[m], (m, truth_tkey[m]), list(psm[lo:hi]), set(pk[lo:hi]), Rg[m]))
        PRl = []
        with Pool(a.procs, initializer=_init2, initargs=(ppm,)) as pool:
            for p, f in pool.imap_unordered(GG.job, jobs, chunksize=2):
                PRl += p
        PR = pd.DataFrame(PRl); PR.to_parquet(f'{OUT}/panel2_products_{name}.parquet')
        n = len(mids)
        g = PR[PR.prank <= 6].sort_values(['mid', 'n_parents', 'p_modcos'], ascending=[True, False, False])
        g1 = g.groupby('mid').head(1); g3 = g.groupby('mid').head(3)
        fire = (g1.n_parents >= 3) & (g1.gscore >= 4)
        tb = R.groupby('mid').tani.max().reindex(mids).fillna(0)
        rep = dict(n=n, products_per_mol=round(len(PR) / n, 1), best_parent_tani_median=float(tb.median()),
                   best_parent_tani_ge07=float((tb >= 0.7).mean()),
                   reach_capped=float(PR[PR.is_truth].mid.nunique() / n),
                   truth_top1=float(g1.is_truth.sum() / n), truth_top3=float(g3[g3.is_truth].mid.nunique() / n),
                   right_rank1=float((fire & g1.is_truth).sum() / n),
                   wrong_new_rank1=float((fire & ~g1.is_truth & ~g1.in_pool).sum() / n),
                   wrong_inpool=float((fire & ~g1.is_truth & g1.in_pool).sum() / n),
                   truth_n_parents=float(PR[PR.is_truth].n_parents.mean()) if PR.is_truth.any() else None)
        report[name] = rep
        print(name, json.dumps(rep), f'{time.time() - t0:.0f}s', flush=True)
    json.dump(report, open(f'{OUT}/panel2_report.json', 'w'), indent=1)
    print('done', f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
