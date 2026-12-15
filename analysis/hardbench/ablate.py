"""Leak / shortcut checks for STEP 2 (scaffold GroupKFold(5), stratum np), each a feature subset:
  full        all features (as train_rank.py)
  spec_only   fragment-vs-spectrum features only (no nn, no pop, no candidate-structure facts, no tani/mass)
  spec_nn     spec_only + nn features
  nostruct    full minus the candidate-structure facts (heavy atoms, rings, aromatic share, n_O, n_N, log_n_k*)
  struct_pop  ONLY candidate-structure facts + pop (no spectrum): measures the 'library compound vs COCONUT' shortcut
Each on full lists and on src-matched lists (rivals = train-set structures only, like the truth).

python analysis/hardbench/ablate.py
"""
import json
import sys

import numpy as np
import pandas as pd

import train_rank as tr

sys.path.insert(0, 'C:/Users/adity/Downloads/Enveda/analysis/hardbench/vendor')
import rr_features as rf  # noqa: E402

OUT = tr.OUT


def base_name(f):
    for suf in ('_c', '_z'):
        if f.endswith(suf):
            f = f[:-len(suf)]
    return f


def main():
    D, feats = tr.build_features()
    scaf, _ = tr.groups_of(D)
    Dn = D[D.stratum == 'np'].copy()
    mids = np.array(sorted(Dn.mid.unique()))
    gk = scaf.reindex(mids).values
    ug = np.unique(gk); rng = np.random.default_rng(0); rng.shuffle(ug)
    fg = {g: i % 5 for i, g in enumerate(ug)}
    Dn['fold'] = Dn.mid.map(dict(zip(mids, [fg[g] for g in gk])))
    struct = set(rf.CAND_FEATURES)
    nnf = {'nn', 'nn_cos', 'nn_fp', 'nn_smax', 'nn_cos_smax', 'nn_fp_smax', 'nn_pos', 'nn_neg'}
    other = {'pop', 'formula_lead', 'formula_share', 'mass_ppm', 'tani_leader'}
    b = {f: base_name(f) for f in feats}
    sets = dict(
        full=feats,
        spec_only=[f for f in feats if b[f] not in struct | nnf | other],
        spec_nn=[f for f in feats if b[f] not in struct | other],
        nostruct=[f for f in feats if b[f] not in struct],
        struct_pop=[f for f in feats if b[f] in struct | {'pop'}],
    )
    rep = {}
    for nm, fs in sets.items():
        Dn['model'] = np.nan
        for f in range(5):
            te = Dn.fold == f
            bst = tr.fit(Dn[~te], fs)
            Dn.loc[te, 'model'] = bst.predict(Dn.loc[te, fs].values.astype(np.float32))
        T = tr.score_table(Dn)
        Dm = Dn[(Dn.is_truth == 1) | Dn.src.isin([1, 3])]
        Dm = Dm[Dm.groupby('mid').mid.transform('size') >= 2]
        rep[nm] = dict(n_feats=len(fs), full=tr.block(T), src_matched=tr.block(tr.score_table(Dm)))
        for k in ('full', 'src_matched'):
            x = rep[nm][k]
            print(f'{nm:10s} {k:11s} n {x["n"]} model {x["model"]["MRR"]:.4f}/{x["model"]["top1"]:.4f} '
                  f'nn_pop {x["nn_pop"]["MRR"]:.4f} rr8 {x["rr8_fused"]["MRR"]:.4f} | d vs nn_pop {x["model_vs_nnpop"]["dMRR"]} '
                  f'{x["model_vs_nnpop"]["dMRR_ci"]} | d vs rr8 {x["model_vs_rr8"]["dMRR"]} {x["model_vs_rr8"]["dMRR_ci"]}', flush=True)
    json.dump(rep, open(f'{OUT}/ablation_report.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
