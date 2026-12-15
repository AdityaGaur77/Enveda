"""Baseline scores A for the site-localization study -> work/siteloc/baseline.parquet (mid, pid, A, A_nnpop, fold).

np stratum : A = hardbench STEP 2 LightGBM out-of-fold score (scheme 'scaffold', nn_ens + pop + RR8 fragment features;
             work/hardbench/step2_oof_ens.parquet). Fold = the same scaffold GroupKFold assignment as train_rank.py.
tims stratum: A = mean of the 5 scaffold-fold models refit here with train_rank.fit on the np molecules (as in
             train_rank.py 'tims_transfer'). Fold = hash of the Murcko scaffold mod 5.
A_nnpop    : z(nn_ens) + 0.5 z(pop) for every molecule (weaker reference).

py -3.11 -I -X utf8 analysis/siteloc/baseline.py
"""
import sys
import zlib

import numpy as np
import pandas as pd

sys.path.insert(0, 'C:/Users/adity/Downloads/Enveda/analysis/hardbench')
import train_rank as tr  # noqa: E402
import eval_baseline as eb  # noqa: E402

OUT = 'C:/Users/adity/Downloads/Enveda/work/siteloc'


def main():
    D, feats = tr.build_features()
    scaf, lib = tr.groups_of(D)
    Dn = D[D.stratum == 'np'].copy(); Dt = D[D.stratum == 'tims'].copy()
    mids = np.array(sorted(Dn.mid.unique()))
    gk = scaf.reindex(mids).values
    ug = np.unique(gk); rng = np.random.default_rng(0); rng.shuffle(ug)
    fog = {g: i % 5 for i, g in enumerate(ug)}
    fold = dict(zip(mids, [fog[g] for g in gk]))
    Dn['fold'] = Dn.mid.map(fold)
    oof = pd.read_parquet('C:/Users/adity/Downloads/Enveda/work/hardbench/step2_oof_ens.parquet')
    oof = oof[oof.scheme == 'scaffold'][['mid', 'pid', 'model']].rename(columns={'model': 'A'})
    Dn = Dn.merge(oof, on=['mid', 'pid'], how='left')
    assert Dn.A.notna().all()
    preds = []
    for f in range(5):
        b = tr.fit(Dn[Dn.fold != f], feats)
        preds.append(b.predict(Dt[feats].values.astype(np.float32)))
        print('fold model', f, flush=True)
    Dt['A'] = np.mean(preds, 0)
    tm = sorted(Dt.mid.unique())
    tsc = scaf.reindex(tm).astype(str).values
    Dt['fold'] = Dt.mid.map(dict(zip(tm, [zlib.crc32(s.encode()) % 5 for s in tsc])))
    B = pd.concat([Dn, Dt])
    B['A_nnpop'] = B.groupby('mid').nn_ens.transform(lambda v: eb.z(v.values)) + \
        0.5 * B.groupby('mid')['pop'].transform(lambda v: eb.z(v.values))
    B[['mid', 'pid', 'stratum', 'is_truth', 'A', 'A_nnpop', 'fold']].to_parquet(f'{OUT}/baseline.parquet')
    for s, g in B.groupby('stratum'):
        r = g.groupby('mid').apply(lambda x: eb.truth_rank(x.A.values, x.is_truth.values))
        print(s, 'MRR A', round(float(np.where(r <= 25, 1 / r, 0).mean()), 4), 'top1', round(float((r == 1).mean()), 4))


if __name__ == '__main__':
    main()
