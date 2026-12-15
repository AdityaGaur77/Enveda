"""Fingerprint twins on the hard bench: wrong candidates whose 2048-bit binary Morgan r2 (sanpier/control nn input)
equals the truth's. How much score do they cost under the strongest bench baselines, and can the spectra tell them apart?

Inputs (read-only): work/hardbench/{bench_hard,bench_hard_spectra,bench_hard_mols,step2_oof_ens}.parquet
                    scratchpad hardbench/struct.npz (packed fp + skey, made with sanpier features.structure)
Outputs: work/fptwins/{pairs.parquet, queries.parquet, report.json}

work/fiora_venv/Scripts/python.exe -I -X utf8 analysis/fptwins/fptwins.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = 'C:/Users/adity/Downloads/Enveda'
sys.path.insert(0, f'{ROOT}/analysis/hardbench')
sys.path.insert(0, f'{ROOT}/analysis/hardbench/vendor')
import build_bench as bb          # noqa: E402
import eval_baseline as eb        # noqa: E402
import frag_rescore as frag       # noqa: E402

HB = f'{ROOT}/work/hardbench'
OUT = f'{ROOT}/work/fptwins'
REL_MIN = 0.05                    # a differential peak must have >= 5% of base-peak intensity


def std_mol(smi):
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    m = Chem.MolFromSmiles(smi)
    Chem.RemoveStereochemistry(m)
    return rdMolStandardize.TautomerEnumerator().Canonicalize(m)


def struct_facts(sm_t, sm_w):
    """atom-pair count / Morgan r4 count separation + isomer type."""
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator as G
    mt, mw = std_mol(sm_t), std_mol(sm_w)
    ap = G.GetAtomPairGenerator()
    m4 = G.GetMorganGenerator(radius=4)
    m2 = G.GetMorganGenerator(radius=2, fpSize=2048)
    sep_ap = ap.GetSparseCountFingerprint(mt).GetNonzeroElements() != ap.GetSparseCountFingerprint(mw).GetNonzeroElements()
    sep_r4 = m4.GetSparseCountFingerprint(mt).GetNonzeroElements() != m4.GetSparseCountFingerprint(mw).GetNonzeroElements()
    sep_r2c = m2.GetCountFingerprintAsNumPy(mt).tobytes() != m2.GetCountFingerprintAsNumPy(mw).tobytes()

    def skel(m):
        e = Chem.RWMol(m)
        for b in e.GetBonds():
            b.SetBondType(Chem.BondType.SINGLE); b.SetIsAromatic(False)
        for a in e.GetAtoms():
            a.SetIsAromatic(False); a.SetNoImplicit(False); a.SetNumExplicitHs(0); a.SetFormalCharge(0)
        try:
            Chem.SanitizeMol(e)
        except Exception:
            return None
        return Chem.MolToSmiles(e)
    st, sw = skel(mt), skel(mw)
    kind = 'unsat_position' if (st is not None and st == sw) else 'skeleton/attachment'
    acyc = mt.GetRingInfo().NumRings() == 0
    return dict(sep_ap=bool(sep_ap), sep_r4=bool(sep_r4), sep_r2count=bool(sep_r2c), kind=kind, truth_acyclic=bool(acyc),
                n_heavy=mt.GetNumAtoms())


def peak_hits(levels, prep, tol):
    """bool per peak: explained by any fragment level (precursor, 1 or 2 cleavages)."""
    iw, q, ns, npk = prep
    hit = np.zeros(npk, bool)
    for arr in levels:
        if len(arr) == 0:
            continue
        a = np.searchsorted(arr, q - tol, 'left'); b = np.searchsorted(arr, q + tol, 'right')
        hit |= (b > a).reshape(ns, npk).any(axis=0)
    return hit


def spectral(sm_t, sm_w, specs, cache):
    c = frag.resolve_cfg(None)
    lt, lw = frag._levels_cached(sm_t, c, cache), frag._levels_cached(sm_w, c, cache)
    if lt is None or lw is None:
        return dict(frag_ok=False)
    same_sets = all(len(a) == len(b) and np.allclose(a, b, atol=1e-4) for a, b in zip(lt, lw))
    n_t = n_w = n_sig_t = n_sig_w = 0; w_t = w_w = 0.0; nspec = 0; spec_with_diff = 0
    for s in specs:
        prep = frag._prep_spectrum(s, c)
        if prep is None:
            continue
        nspec += 1
        ht, hw = peak_hits(lt, prep, c['tol']), peak_hits(lw, prep, c['tol'])
        it = np.asarray(s['it'], float); it = it[np.isfinite(np.asarray(s['mz'], float)) & np.isfinite(it) & (it > 0)]
        iw = prep[0]
        ot, ow = ht & ~hw, hw & ~ht
        n_t += int(ot.sum()); n_w += int(ow.sum())
        n_sig_t += int((ot & (it >= REL_MIN)).sum()); n_sig_w += int((ow & (it >= REL_MIN)).sum())
        w_t += float(iw[ot].sum()); w_w += float(iw[ow].sum())
        spec_with_diff += int(((ot | ow) & (it >= REL_MIN)).any())
    return dict(frag_ok=True, frag_sets_identical=bool(same_sets), nspec=nspec, peaks_truth_only=n_t, peaks_twin_only=n_w,
                sig_truth_only=n_sig_t, sig_twin_only=n_sig_w, int_truth_only=w_t / max(nspec, 1),
                int_twin_only=w_w / max(nspec, 1), spec_with_sig_diff=spec_with_diff)


def rank_of(sc, y):
    return eb.truth_rank(sc, y)


def main():
    os.makedirs(OUT, exist_ok=True)
    C = pd.read_parquet(f'{HB}/bench_hard.parquet')
    M = pd.read_parquet(f'{HB}/bench_hard_mols.parquet').set_index('mid')
    S = pd.read_parquet(f'{HB}/bench_hard_spectra.parquet')
    O = pd.read_parquet(f'{HB}/step2_oof_ens.parquet')
    O = O[O.scheme == 'scaffold'].set_index(['mid', 'pid']).model
    st = np.load(f'{bb.TMP}/struct.npz', allow_pickle=False)
    pos = {int(p): i for i, p in enumerate(st['pids'])}
    FP, SK = st['fp'], st['skey']
    Sg = {m: g for m, g in S.groupby('mid', sort=False)}
    cache, prs, qs = {}, [], []
    for n, (mid, g) in enumerate(C.groupby('mid', sort=False)):
        g = g.reset_index(drop=True)
        y = g.is_truth.values
        ix = np.array([pos[int(p)] for p in g.pid])
        fp = FP[ix]; sk = SK[ix]
        t = int(np.flatnonzero(y == 1)[0])
        twin = np.array([(i != t) and sk[i] != sk[t] and np.array_equal(fp[i], fp[t]) for i in range(len(g))])
        dupkey = int(sum((i != t) and sk[i] == sk[t] for i in range(len(g))))
        nn_ens = 0.5 * eb.z(g.nn.values) + 0.5 * eb.z(g.nn_ctrl.values)
        base = eb.z(nn_ens) + 0.5 * eb.z(g['pop'].values)
        S_ = dict(nn_ens=nn_ens, base=base, rail=eb.fused_rr8(g, base, 1.0),
                  frag=np.nan_to_num(g.frag_def.values, nan=-1))
        if g.stratum.iloc[0] == 'np':
            S_['lgbm'] = O.reindex(list(zip([mid] * len(g), g.pid.values))).values
        q = dict(mid=mid, stratum=g.stratum.iloc[0], n=len(g), n_twin=int(twin.sum()), dup_key=dupkey)
        for k, v in S_.items():
            r = rank_of(v, y)
            above = v > v[t]; tie = v == v[t]
            q[f'r_{k}'] = r
            q[f'tw_above_{k}'] = int((above & twin).sum())
            q[f'tw_tie_{k}'] = int((tie & twin).sum())
            q[f'r_or_{k}'] = 1 + int((above & ~twin).sum())
        qs.append(q)
        if twin.any():
            specs = [dict(mz=r.mz, it=r.it, prec=r.prec, adduct=r.adduct,
                          mode=1 if str(r.mode).lower() == 'positive' else -1) for r in Sg[mid].itertuples()]
            for i in np.flatnonzero(twin):
                p = dict(mid=mid, stratum=q['stratum'], pid=int(g.pid[i]), truth_smiles=g.smiles[t], twin_smiles=g.smiles[i],
                         same_formula=bool(g.formula[i] == g.formula[t]), nn_diff=float(g.nn[i] - g.nn[t]),
                         nnc_diff=float(g.nn_ctrl[i] - g.nn_ctrl[t]), pop_diff=float(g['pop'][i] - g['pop'][t]),
                         frag_diff=float(g.frag_def[i] - g.frag_def[t]))
                for k, v in S_.items():
                    p[f'above_{k}'] = bool(v[i] > v[t])
                p.update(struct_facts(g.smiles[t], g.smiles[i]))
                p.update(spectral(g.smiles[t], g.smiles[i], specs, cache))
                prs.append(p)
        if (n + 1) % 500 == 0:
            bb.log(n + 1, 'queries', len(prs), 'pairs')
    Q = pd.DataFrame(qs); P = pd.DataFrame(prs)
    Q.to_parquet(f'{OUT}/queries.parquet', index=False); P.to_parquet(f'{OUT}/pairs.parquet', index=False)
    rr = lambda r: np.where(r <= 25, 1.0 / r, 0.0)
    rep = {}
    for strat in ['np', 'tims']:
        q = Q[Q.stratum == strat]; p = P[P.stratum == strat]
        tq = q[q.n_twin > 0]
        o = dict(n_queries=int(len(q)), twin_queries=int(len(tq)), twin_pairs=int(len(p)),
                 truth_dup_key_rows=int(q.dup_key.sum()),
                 twin_truth_acyclic=int(p.drop_duplicates('mid').truth_acyclic.sum()) if len(p) else 0,
                 pairs_same_formula=int(p.same_formula.sum()) if len(p) else 0,
                 pairs_identical_nn=int(((p.nn_diff.abs() < 1e-5) & (p.nnc_diff.abs() < 1e-5)).sum()) if len(p) else 0,
                 pairs_sep_atompair=int(p.sep_ap.sum()) if len(p) else 0,
                 pairs_unsep_r4count=int((~p.sep_r4).sum()) if len(p) else 0,
                 pairs_unsep_r2count=int((~p.sep_r2count).sum()) if len(p) else 0, scores={})
        for k in ['nn_ens', 'base', 'frag', 'rail', 'lgbm']:
            if f'r_{k}' not in q or q[f'r_{k}'].isna().all():
                continue
            m0, m1 = rr(q[f'r_{k}']).mean(), rr(q[f'r_or_{k}']).mean()
            d = rr(tq[f'r_or_{k}']) - rr(tq[f'r_{k}'])
            o['scores'][k] = dict(MRR=round(float(m0), 4), MRR_oracle=round(float(m1), 4), gain=round(float(m1 - m0), 4),
                                  queries_twin_above=int((tq[f'tw_above_{k}'] > 0).sum()),
                                  queries_twin_tied_only=int(((tq[f'tw_above_{k}'] == 0) & (tq[f'tw_tie_{k}'] > 0)).sum()),
                                  queries_rank_changes=int((d > 0).sum()),
                                  queries_truth_would_be_top1=int(((tq[f'r_or_{k}'] == 1) & (tq[f'r_{k}'] > 1)).sum()),
                                  twin_query_MRR=round(float(rr(tq[f'r_{k}']).mean()), 4) if len(tq) else None,
                                  twin_query_MRR_oracle=round(float(rr(tq[f'r_or_{k}']).mean()), 4) if len(tq) else None)
        # spectral distinguishability of the pairs still above the truth under the deployed-like rail
        for k in ['rail', 'lgbm']:
            if f'above_{k}' not in p or not len(p):
                continue
            a = p[p[f'above_{k}'] == True]                         # noqa: E712
            if not len(a):
                continue
            dist = (a.sig_truth_only + a.sig_twin_only) > 0
            o[f'residual_{k}'] = dict(
                pairs=int(len(a)), queries=int(a.mid.nunique()),
                frag_sets_identical=int(a.frag_sets_identical.sum()),
                distinguishable=int(dist.sum()), not_distinguishable=int((~dist).sum()),
                dist_favours_truth=int((dist & (a.int_truth_only > a.int_twin_only)).sum()),
                dist_favours_twin=int((dist & (a.int_truth_only < a.int_twin_only)).sum()),
                kind_unsat_position=int((a.kind == 'unsat_position').sum()),
                notdist_unsat_position=int(((~dist) & (a.kind == 'unsat_position')).sum()),
                queries_with_any_dist_pair=int(a[dist].mid.nunique()),
                median_sig_peaks_diff=float((a.sig_truth_only + a.sig_twin_only).median()))
        o['all_pairs_dist'] = int(((p.sig_truth_only + p.sig_twin_only) > 0).sum()) if len(p) else 0
        o['all_pairs_kind_unsat'] = int((p.kind == 'unsat_position').sum()) if len(p) else 0
        rep[strat] = o
    json.dump(rep, open(f'{OUT}/report.json', 'w'), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
