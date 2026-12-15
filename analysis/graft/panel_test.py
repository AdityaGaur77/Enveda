"""graft on the most test-like data: the 250 enveda-np-examples molecules (Enveda natural products, timsTOF).

Each molecule is treated as hidden. Parent variants:
  hidden   measured library WITHOUT any spectrum of the 250 example molecules (all of them unknown, like the hidden test)
  sibling  measured library without the truth only (the other 249 examples keep their timsTOF spectra) -> hidden vs
           sibling = value of solved same-source molecules as parents ("test-set siblings" idea)
  sim      simulated GLACIER [M+H]+ library of 335k COCONUT structures (truth excluded)
  union    hidden + sim parents interleaved (top 10 each)
Then graft (gen_graft.job: caps 15/10/6, 20 parents) and the model-free consensus rule: top product by (n_parents,
parent score) over 6 parents; rank 1 if n_parents >= 3 and gscore >= 3, else rank 2 if n_parents >= 2.
dR = reciprocal rank won on a molecule whose truth is absent from every list.
Also: oracle sibling relations inside the 250 (is a molecule one swap away from another example?).

fiora_venv python -I -X utf8 analysis/graft/panel_test.py [--procs 10]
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
SL = f'{ROOT}/work/siteloc'
sys.path.insert(0, f'{ROOT}/analysis/siteloc'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import retrieve as RT  # noqa: E402
import gen_graft as GG  # noqa: E402

K = 20


def load_panel():
    import pyarrow.dataset as ds
    t = ds.dataset(f'{ROOT}/data/train.parquet').to_table(
        filter=ds.field('ingest_lib') == 'enveda-np-examples',
        columns=['inchikey14', 'normalized_smiles', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'])
    return t.to_pandas()


def queries(T):
    Q = []
    for key, g in T.groupby('inchikey14', sort=False):
        vc = g.adduct.value_counts()
        ad = '[M+H]+' if '[M+H]+' in vc.index else ('[M-H]-' if '[M-H]-' in vc.index else vc.index[0])
        for r in g[g.adduct == ad].head(3).itertuples():
            mz, w = RT.prep(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
            if len(mz) >= 3:
                Q.append(dict(mid=key, adduct=ad, prec=r.precursor_mz, mz=mz, w=w))
    return pd.DataFrame(Q)


def retrieve_measured(Q, ex_keys):
    """Return {variant: DataFrame(mid, kid, modcos)} for variants hidden / sibling."""
    L = np.load(f'{SL}/lib.npz')
    lk, la, lp, off, lmz, lw = L['key'], L['adduct'], L['prec'], L['off'], L['mz'], L['w']
    KS = pd.read_parquet(f'{SL}/keys.parquet'); kstr = KS.key.values; ksmi = KS.smiles.values
    kidx = {k: i for i, k in enumerate(kstr)}
    ex_idx = np.array(sorted(kidx[k] for k in ex_keys if k in kidx))
    res = {'hidden': [], 'sibling': []}
    for ad, qg in Q.groupby('adduct'):
        code = RT.ADDUCTS.index(ad)
        rows = np.where(la == code)[0]
        mzl = [lmz[off[i]:off[i + 1]] for i in rows]; wl = [lw[off[i]:off[i + 1]] for i in rows]
        LF, LN = RT.vecs(mzl, wl, lp[rows]); LFt, LNt = LF.T.tocsr(), LN.T.tocsr()
        QF, QN = RT.vecs(list(qg.mz), list(qg.w), qg.prec.values)
        qg = qg.reset_index(drop=True); prow = lp[rows]; krow = lk[rows]
        is_ex = np.isin(krow, ex_idx)
        for c0 in range(0, len(qg), 32):
            sl = slice(c0, min(c0 + 32, len(qg)))
            Sc = (QF[sl] @ LFt).toarray() + (QN[sl] @ LNt).toarray()
            for qi in range(sl.start, sl.stop):
                q = qg.iloc[qi]; s0 = Sc[qi - sl.start]
                far = np.abs(prow - q.prec) > 300
                for var, bad in (('hidden', far | is_ex), ('sibling', far | (krow == kidx.get(q.mid, -1)))):
                    s = s0.copy(); s[bad] = -1
                    kk = min(RT.PRE, len(s) - 1)
                    top = np.argpartition(-s, kk)[:kk]; top = top[s[top] > 0]
                    for j in top:
                        li = rows[j]
                        sc, _ = RT.modcos(q.mz, q.w, q.prec, lmz[off[li]:off[li + 1]], lw[off[li]:off[li + 1]], lp[li], RT.TOL)
                        res[var].append((q.mid, int(lk[li]), float(sc)))
        print('measured', ad, len(qg), flush=True)
    out = {}
    for var, r in res.items():
        R = pd.DataFrame(r, columns=['mid', 'kid', 'modcos']).sort_values('modcos', ascending=False).drop_duplicates(['mid', 'kid'])
        R = R.groupby('mid').head(K * 2).copy()
        R['psmiles'] = ksmi[R.kid.values]; R['pskey'] = kstr[R.kid.values]
        out[var] = R
    return out


def retrieve_sim(Q, truth_tkey):
    L = np.load(f'{OUT}/simlib.npz', allow_pickle=True)
    lsmi, lp, off, lmz, lw = L['smiles'], L['prec'], L['off'], L['mz'], L['w']
    CK = pd.read_parquet(f'{ROOT}/ext/yangkuangou__coconut-2026-10-casmi26-keys/coconut_casmi26_keys.parquet',
                         columns=['smiles', 'official_key14'])
    k_of = dict(zip(CK.smiles, CK.official_key14))
    lkey = np.array([k_of.get(s, '') for s in lsmi], dtype=object)
    Q = Q[Q.adduct == '[M+H]+'].reset_index(drop=True)
    mzl = [lmz[off[i]:off[i + 1]] for i in range(len(lsmi))]; wl = [lw[off[i]:off[i + 1]] for i in range(len(lsmi))]
    LF, LN = RT.vecs(mzl, wl, lp); LFt, LNt = LF.T.tocsr(), LN.T.tocsr()
    QF, QN = RT.vecs(list(Q.mz), list(Q.w), Q.prec.values)
    res = []
    for c0 in range(0, len(Q), 32):
        sl = slice(c0, min(c0 + 32, len(Q)))
        Sc = (QF[sl] @ LFt).toarray() + (QN[sl] @ LNt).toarray()
        for qi in range(sl.start, sl.stop):
            q = Q.iloc[qi]; s = Sc[qi - sl.start]
            s[np.abs(lp - q.prec) > 300] = -1
            top = np.argpartition(-s, RT.PRE)[:RT.PRE]; top = top[s[top] > 0]
            for j in top:
                if lkey[j] == truth_tkey[q.mid] or lkey[j] == q.mid:
                    continue
                sc, _ = RT.modcos(q.mz, q.w, q.prec, lmz[off[j]:off[j + 1]], lw[off[j]:off[j + 1]], lp[j], RT.TOL)
                res.append((q.mid, int(j), float(sc)))
    R = pd.DataFrame(res, columns=['mid', 'kid', 'modcos']).sort_values('modcos', ascending=False).drop_duplicates(['mid', 'kid'])
    R = R.groupby('mid').head(K * 2).copy()
    R['psmiles'] = lsmi[R.kid.values]; R['pskey'] = lkey[R.kid.values]
    print('sim queries', len(Q), 'mols', Q.mid.nunique(), flush=True)
    return R


def _tk_job(smi):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    try:
        m = Chem.MolFromSmiles(smi); Chem.RemoveStereochemistry(m)
        return smi, Chem.MolToInchiKey(rdMolStandardize.TautomerEnumerator().Canonicalize(m))[:14]
    except Exception:
        return smi, ''


def rule(PR, mids, kmax=6):
    g = PR[PR.prank <= kmax].sort_values(['mid', 'n_parents', 'p_modcos'], ascending=[True, False, False]).groupby('mid').head(1)
    g = g.set_index('mid').reindex(mids)
    npar = g.n_parents.fillna(0).values; gs = g.gscore.fillna(0).values
    pos = np.where((npar >= 3) & (gs >= 3), 1, np.where(npar >= 2, 2, 0))
    is_t = g.is_truth.fillna(False).values.astype(bool)
    dR = np.where(is_t & (pos > 0), 1.0 / np.maximum(pos, 1), 0.0)
    return dict(top_is_truth=float(is_t.mean()), rank1_insert_share=float((pos == 1).mean()),
                rank2_insert_share=float((pos == 2).mean()), dR=float(dR.mean()),
                wrong_rank1_insert=float(((pos == 1) & ~is_t).mean()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--procs', type=int, default=10)
    a = ap.parse_args()
    t0 = time.time()
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.Descriptors import ExactMolWt
    RDLogger.DisableLog('rdApp.*')
    T = load_panel()
    mol = T.drop_duplicates('inchikey14').set_index('inchikey14').normalized_smiles
    mids = list(mol.index)
    print('panel molecules', len(mids), 'spectra', len(T), f'{time.time() - t0:.0f}s', flush=True)
    Q = queries(T)
    with Pool(a.procs) as pool:
        truth_tkey = dict((k, v) for k, v in zip(mids, [x[1] for x in pool.map(_tk_job, [mol[m] for m in mids])]))
    meas = retrieve_measured(Q, set(mids))
    print('measured retrieval done', f'{time.time() - t0:.0f}s', flush=True)
    sim = retrieve_sim(Q, truth_tkey)
    print('sim retrieval done', f'{time.time() - t0:.0f}s', flush=True)
    # metric keys of all parents (drop tautomer / stereo copies of the truth)
    allp = pd.concat([meas['hidden'], meas['sibling'], sim]).psmiles.unique().tolist()
    with Pool(a.procs) as pool:
        ptk = dict(pool.map(_tk_job, allp, chunksize=64))
    P = pd.read_parquet(f'{ROOT}/ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet', columns=['key', 'smiles', 'mass'])
    pk, psm, pm = P.key.values, P.smiles.values, P.mass.values
    assert (np.diff(pm) >= 0).all()
    target = {m: ExactMolWt(Chem.MolFromSmiles(mol[m])) for m in mids}
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    tfp = {m: gen.GetFingerprint(Chem.MolFromSmiles(mol[m])) for m in mids}

    def parents_of(R):
        R = R[[ptk.get(s, '') != truth_tkey[m] for m, s in zip(R.mid, R.psmiles)]].copy()
        R['ptk'] = [ptk.get(s, '') for s in R.psmiles]
        R = R.sort_values(['mid', 'modcos'], ascending=[True, False]).drop_duplicates(['mid', 'ptk'])
        R['prank'] = R.groupby('mid').cumcount() + 1
        return R[R.prank <= K]

    PAR = {v: parents_of(meas[v]) for v in ('hidden', 'sibling')}
    PAR['sim'] = parents_of(sim)
    u = pd.concat([PAR['hidden'][PAR['hidden'].prank <= 10].assign(prank=lambda d: 2 * d.prank - 1),
                   PAR['sim'][PAR['sim'].prank <= 10].assign(prank=lambda d: 2 * d.prank)])
    u = u.sort_values(['mid', 'prank']).drop_duplicates(['mid', 'ptk'])
    u['prank'] = u.groupby('mid').cumcount() + 1
    PAR['union'] = u
    report = {}
    for v, R in PAR.items():
        R = R.copy()
        R['tani'] = [DataStructs.TanimotoSimilarity(gen.GetFingerprint(Chem.MolFromSmiles(s)), tfp[m]) for m, s in zip(R.mid, R.psmiles)]
        Rg = {m: list(zip(g.prank, g.psmiles, g.modcos)) for m, g in R.groupby('mid')}
        jobs = []
        for m in mids:
            if m not in Rg:
                continue
            lo, hi = np.searchsorted(pm, [target[m] * (1 - 1e-5), target[m] * (1 + 1e-5)])
            jobs.append((m, target[m], mol[m], (m, truth_tkey[m]), list(psm[lo:hi]), set(pk[lo:hi]), Rg[m]))
        PRl, FRl = [], []
        with Pool(a.procs, initializer=GG._init, initargs=(3, 6)) as pool:
            for p, f in pool.imap_unordered(GG.job, jobs, chunksize=2):
                PRl += p; FRl += f
        PR = pd.DataFrame(PRl); FR = pd.DataFrame(FRl)
        PR.to_parquet(f'{OUT}/panel_products_{v}.parquet')
        n = len(mids)
        tb = R.groupby('mid').tani.max().reindex(mids).fillna(0)
        rep = dict(n=n, mols_with_parents=len(jobs), top1_parent_score_median=float(R[R.prank == 1].modcos.median()),
                   best_parent_tani_ge07=float((tb >= 0.7).mean()), best_parent_tani_ge05=float((tb >= 0.5).mean()),
                   reach_uncapped={k: float(FR[FR.prank <= k].groupby('mid').expressible.any().sum() / n) for k in (1, 3, 6, 20)},
                   reach_capped={k: float(PR[(PR.prank <= k) & PR.is_truth].mid.nunique() / n) for k in (1, 3, 6, 20)},
                   rule_k6=rule(PR, mids, 6), rule_k20=rule(PR, mids, 20),
                   truth_n_parents=float(PR[PR.is_truth].n_parents.mean()) if PR.is_truth.any() else None,
                   wrong_n_parents=float(PR[~PR.is_truth].n_parents.mean()))
        report[v] = rep
        print(v, json.dumps(rep), f'{time.time() - t0:.0f}s', flush=True)
    # ---- oracle sibling relations inside the 250
    GG._init(3, 6)
    GR, lib = GG._G['GR'], GG._G['lib']
    fps = [tfp[m] for m in mids]
    best, hit = [], 0
    for i, m in enumerate(mids):
        sims = np.array(DataStructs.BulkTanimotoSimilarity(fps[i], fps)); sims[i] = -1
        for j in range(len(mids)):
            if truth_tkey[mids[j]] == truth_tkey[m]:
                sims[j] = -1
        best.append(float(sims.max()))
        ok = False
        mt = Chem.MolFromSmiles(mol[m]); Chem.RemoveStereochemistry(mt)
        th = GG._ghash(mt)
        for j in np.argsort(-sims)[:8]:
            if sims[j] < 0.35:
                break
            d = target[m] - target[mids[j]]
            cands = GR.graft(mol[mids[j]], d, lib, tol=5e-6 * target[m], max_products=300)
            if abs(d) < 5e-6 * target[m]:
                cands = cands + GR.graft_iso(mol[mids[j]], lib)
            for s, _, _ in cands:
                mm = Chem.MolFromSmiles(s)
                if mm is not None and GG._ghash(mm) == th and GG._tkey(mm) == truth_tkey[m]:
                    ok = True; break
            if ok:
                break
        hit += ok
    best = np.array(best)
    report['siblings_oracle'] = dict(best_sibling_tani_ge07=float((best >= 0.7).mean()), ge05=float((best >= 0.5).mean()),
                                     one_swap_from_another_example=hit / len(mids))
    print('siblings', json.dumps(report['siblings_oracle']), f'{time.time() - t0:.0f}s', flush=True)
    json.dump(report, open(f'{OUT}/panel_report.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
