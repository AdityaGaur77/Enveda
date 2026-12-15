"""AN_ADDSET kill test: does the SET of ion types a molecule shows (and does not show) pick the truth among
same-formula isomers?  Fit P(adduct seen | functional groups) on enveda-180 (same timsTOF, drug-like), test on
enveda-np-examples (250 NP, test-like) against same-formula decoys from the 710k v2 pool.
Control: shuffle adduct sets across NP molecules (same polarity pattern), 200 draws.
usage: python analysis/deepseek/an_addset.py   -> analysis/deepseek/work/an_addset.json
"""
import json, hashlib, numpy as np, pandas as pd, pyarrow.parquet as pq
from multiprocessing import Pool
from rdkit import Chem, RDLogger
from rdkit.Chem import Fragments, Descriptors
RDLogger.DisableLog('rdApp.*')
TA = ['[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+',
      '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-']
POS = [a for a in TA if a.endswith('+')]
FR = [(n, f) for n, f in Descriptors.descList if n.startswith('fr_')] + \
     [('TPSA', Descriptors.TPSA), ('LogP', Descriptors.MolLogP), ('HBD', Descriptors.NumHDonors),
      ('HBA', Descriptors.NumHAcceptors), ('nHeavy', Descriptors.HeavyAtomCount)]


def feats(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    return [float(f(m)) for _, f in FR]


def molsets(df):
    g = df[df.adduct.isin(TA)].groupby('inchikey14')
    out = {}
    for k, s in g:
        seen = set(s.adduct)
        out[k] = dict(smi=s.normalized_smiles.iloc[0], seen=seen,
                      pos=any(a in POS for a in seen), neg=any(a not in POS for a in seen))
    return out


def loglik(models, X, seen, pos, neg):
    ll = np.zeros(len(X))
    for a, (mdl, mu, sd) in models.items():
        if (a in POS and not pos) or (a not in POS and not neg):
            continue   # polarity not acquired for this molecule -> no evidence
        p = np.clip(mdl.predict_proba((X - mu) / sd)[:, 1], 1e-4, 1 - 1e-4)
        ll += np.log(p) if a in seen else np.log(1 - p)
    return ll


def main():
    from sklearn.linear_model import LogisticRegression
    t = pq.read_table('data/train.parquet', columns=['ingest_lib', 'inchikey14', 'normalized_smiles', 'adduct'],
                      filters=[('ingest_lib', 'in', ['enveda-180', 'enveda-np-examples'])]).to_pandas()
    tr = molsets(t[t.ingest_lib == 'enveda-180'])
    te = molsets(t[t.ingest_lib == 'enveda-np-examples'])
    te = {k: v for k, v in te.items() if k not in tr}
    keys = sorted(tr, key=lambda k: hashlib.md5(k.encode()).hexdigest())[:60000]
    with Pool(12) as p:
        F = p.map(feats, [tr[k]['smi'] for k in keys], chunksize=500)
    ok = [i for i, f in enumerate(F) if f is not None]
    X = np.array([F[i] for i in ok]); keys = [keys[i] for i in ok]
    mu, sd = X.mean(0), X.std(0) + 1e-6
    models = {}
    for a in TA:
        pol = 'pos' if a in POS else 'neg'
        idx = [i for i, k in enumerate(keys) if tr[k][pol]]
        y = np.array([a in tr[keys[i]]['seen'] for i in idx])
        if y.sum() < 30:
            continue
        mdl = LogisticRegression(C=0.3, max_iter=400).fit((X[idx] - mu) / sd, y)
        models[a] = (mdl, mu, sd)
    # decoys: same-formula pool members
    pool = pq.read_table('ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet', columns=['key', 'smiles', 'formula']).to_pandas()
    byf = pool.groupby('formula')
    rng = np.random.default_rng(0)
    rows = []
    for k, v in te.items():
        m = Chem.MolFromSmiles(v['smi'])
        if m is None:
            continue
        f = Chem.rdMolDescriptors.CalcMolFormula(m)
        if f not in byf.groups:
            continue
        d = byf.get_group(f)
        d = d[d.key != k]
        if len(d) < 5:
            continue
        d = d.sample(min(200, len(d)), random_state=0)
        Fd = [feats(s) for s in d.smiles]
        Fd = [x for x in Fd if x is not None]
        rows.append(dict(k=k, Xt=np.array(feats(v['smi'])), Xd=np.array(Fd), seen=v['seen'], pos=v['pos'], neg=v['neg'],
                         n_seen=len(v['seen'])))

    def auc_of(assign):
        aucs, top = [], []
        for r, (seen, pos, neg) in zip(rows, assign):
            lt = loglik(models, r['Xt'][None], seen, pos, neg)[0]
            ld = loglik(models, r['Xd'], seen, pos, neg)
            aucs.append(((ld < lt).sum() + 0.5 * (ld == lt).sum()) / len(ld))
        return float(np.mean(aucs)), aucs

    real = [(r['seen'], r['pos'], r['neg']) for r in rows]
    auc, per = auc_of(real)
    null = []
    for _ in range(200):   # shuffle sets among molecules with the same polarity pattern
        sh = list(real)
        for pat in {(p, n) for _, p, n in real}:
            ix = [i for i, x in enumerate(real) if (x[1], x[2]) == pat]
            perm = rng.permutation(ix)
            for i, j in zip(ix, perm):
                sh[i] = real[j]
        null.append(auc_of(sh)[0])
    per = np.array(per)
    ns = np.array([r['n_seen'] for r in rows])
    res = dict(n_train=len(keys), n_test=len(rows), adducts_modelled=list(models), auc=auc,
               null_mean=float(np.mean(null)), null_p95=float(np.percentile(null, 95)), null_max=float(np.max(null)),
               auc_by_nseen={int(n): [round(float(per[ns == n].mean()), 3), int((ns == n).sum())] for n in sorted(set(ns))},
               frac_truth_top10pct=float((per >= 0.9).mean()), median_decoys=int(np.median([len(r['Xd']) for r in rows])))
    json.dump(res, open('analysis/deepseek/work/an_addset.json', 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
