"""R14_NPX step 1-2: rebuild the NPX classifier exactly as decoded, then cache
p_np / in_table for every candidate of the leak-free benches.

Writes analysis/deepseek/work/r14n_npx_cache.parquet + r14n_npx_train.json
"""
import json, math, pickle, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors
from sklearn.metrics import roc_auc_score

RDLogger.DisableLog('rdApp.*')
ROOT = Path(__file__).resolve().parents[2]
W = ROOT / 'analysis/deepseek/work'
NAT = ROOT / 'analysis/deepseek/p524_kaggle_out/natural_product_knowledge_table/natural_products.parquet'
POOL = ROOT / 'ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet'
TRAIN = ROOT / 'data/train.parquet'

N = 25000
SEED = 0
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
HAL = {'F', 'Cl', 'Br', 'I'}


def feats(smi):
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        atoms = [a.GetSymbol() for a in mol.GetAtoms()]
        heavy = max(1, mol.GetNumHeavyAtoms())
        n_c = atoms.count('C')
        desc = [
            Descriptors.MolWt(mol), Descriptors.MolLogP(mol), Descriptors.TPSA(mol),
            rdMolDescriptors.CalcFractionCSP3(mol), rdMolDescriptors.CalcNumRings(mol),
            rdMolDescriptors.CalcNumAromaticRings(mol), rdMolDescriptors.CalcNumAliphaticRings(mol),
            rdMolDescriptors.CalcNumHBD(mol), rdMolDescriptors.CalcNumHBA(mol),
            rdMolDescriptors.CalcNumAmideBonds(mol), rdMolDescriptors.CalcNumRotatableBonds(mol),
            heavy, atoms.count('N') / heavy, atoms.count('O') / heavy, atoms.count('S'),
            sum(a in HAL for a in atoms), atoms.count('O') / max(1, n_c),
            atoms.count('N') / max(1, n_c),
            len(Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)),
        ]
        fp = np.asarray(GEN.GetCountFingerprintAsNumPy(mol), dtype=np.float32)
        return np.concatenate([fp, np.asarray(desc, dtype=np.float32)])
    except Exception:
        return None


def key14(smi):
    try:
        m = Chem.MolFromSmiles(smi)
        return (Chem.MolToInchiKey(m)[:14] or None) if m is not None else None
    except Exception:
        return None


def load_benches():
    """Return dict name -> list of (mid, [smiles in pre-NPX order], truth_index or None)."""
    out = {}
    # A. v69-fair clean sim (234 molecules), shipped 25-list = sub_rank order
    rows = []
    for k in (0, 1, 2):
        p = ROOT / f'work/out_v69-fair{k}/rank_rows.parquet'
        d = pd.read_parquet(p, columns=['mid', 'smiles', 'sub_rank', 'is_truth', 'src'])
        d = d[d.sub_rank <= 25].sort_values(['mid', 'sub_rank'])
        for mid, g in d.groupby('mid'):
            smi = [str(s) for s in g.smiles]
            t = next((i for i, f in enumerate(g.is_truth) if int(f)), None)
            rows.append((str(mid), smi, t))
    out['v69fair'] = rows

    # B. web1208_v69 (195 NP queries with final ranks + truth flags)
    c = pd.read_parquet(W / 'web1208_v69_cands.parquet')
    c['final_rank'] = pd.to_numeric(c.final_rank, errors='coerce')
    rows = []
    for qk, g in c.sort_values(['qk', 'final_rank']).groupby('qk', sort=False):
        smi = [str(s) for s in g.smiles]
        t = next((i for i, f in enumerate(g.is_truth) if int(f)), None)
        rows.append((str(qk), smi, t))
    out['web1208v69'] = rows

    # C. timsTOF clean (104 held-out queries): top-25 of z(cp)+z(v11) over the 300-prefix
    sc = pickle.load(open(W / 'r8_tims_scores_300.pkl', 'rb'))
    rows = []
    for r in sc['rows']:
        cp = np.asarray(r['cp'], float)
        v11 = np.asarray(r['v11'], float)

        def z(x):
            m, s = np.nanmean(x), np.nanstd(x)
            return (x - m) / (s if s > 0 else 1.0)

        key = z(cp) + z(v11)
        order = np.argsort(-key, kind='stable')[:25]
        smi = [str(r['smiles'][i]) for i in order]
        t = next((i for i in order if r['keys'][i] == r['qk']), None)
        rows.append((str(r['qk']), smi, t))
    out['tims104'] = rows
    return out


def main():
    t0 = time.monotonic()
    benches = load_benches()
    for k, v in benches.items():
        print(f'[{k}] molecules={len(v)} truth_present={sum(x[2] is not None for x in v)}', flush=True)

    nat = pd.read_parquet(NAT, columns=['ik14', 'smiles']).dropna().drop_duplicates('ik14')
    tbl = pq.read_table(TRAIN, columns=['ingest_lib', 'inchikey14', 'normalized_smiles'])
    tbl = tbl.filter(pc.is_in(tbl['ingest_lib'], value_set=pa.array(['enveda-180', 'enveda-np-examples'])))
    tr = tbl.to_pandas().drop_duplicates(['ingest_lib', 'inchikey14'])
    syn = tr[(tr['ingest_lib'] == 'enveda-180') & ~tr['inchikey14'].isin(set(nat['ik14']))]
    ex = tr[tr['ingest_lib'] == 'enveda-np-examples']
    nat = nat[~nat['ik14'].isin(set(ex['inchikey14']))]
    print(f'naturals={len(nat)} synthetic={len(syn)} np_examples={len(ex)}', flush=True)

    rng = np.random.default_rng(SEED)
    pos = nat.sample(min(N + 2000, len(nat)), random_state=SEED)['smiles'].tolist()
    neg = syn.sample(min(N + 2000, len(syn)), random_state=SEED)['normalized_smiles'].tolist()

    X, y = [], []
    for lab, group in ((1, pos), (0, neg)):
        for s in group:
            f = feats(s)
            if f is not None:
                X.append(f); y.append(lab)
        print(f'  featurised lab={lab} total={len(X)} t={time.monotonic()-t0:.0f}s', flush=True)
    X, y = np.stack(X), np.asarray(y)
    perm = rng.permutation(len(y))
    X, y = X[perm], y[perm]
    hold = min(4000, len(y) // 5)
    min_leaf = min(40, max(1, (len(y) - hold) // 8))
    import lightgbm as lgb
    model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63,
                               min_child_samples=min_leaf, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.5, random_state=SEED, n_jobs=4, verbose=-1)
    model.fit(X[hold:], y[hold:])
    auc = float(roc_auc_score(y[:hold], model.predict_proba(X[:hold])[:, 1]))
    exf = [f for f in (feats(s) for s in ex['normalized_smiles']) if f is not None]
    ex_p = model.predict_proba(np.stack(exf))[:, 1] if exf else np.array([])
    info = dict(
        train=int(len(y) - hold), auc_holdout=round(auc, 4), np_examples=int(len(ex_p)),
        np_examples_median_p=round(float(np.median(ex_p)), 3) if len(ex_p) else None,
        np_examples_share_p_gt_0_5=round(float((ex_p > 0.5).mean()), 3) if len(ex_p) else None,
        engine='lightgbm', n_pos=int(y.sum()), n_neg=int((1 - y).sum()),
    )
    info['gate_ok'] = bool(auc >= 0.9 and len(ex_p) >= 50 and float(np.median(ex_p)) >= 0.6)
    table = set(nat['ik14']) | set(ex['inchikey14'])
    pm = pq.read_table(POOL, columns=['key', 'src']).to_pandas()
    table |= set(pm.loc[pm['src'] >= 2, 'key'])
    info['table_keys'] = len(table)
    # alternative official table (tautomer-canonical scorer_key) for the in_table audit
    tbl2 = pd.read_parquet(NAT, columns=['ik14', 'scorer_key'])
    scorer_table = set(tbl2.scorer_key.dropna()) | set(ex['inchikey14']) | set(pm.loc[pm['src'] >= 2, 'key'])
    info['scorer_table_keys'] = len(scorer_table)
    print('TRAIN', json.dumps(info, sort_keys=True), flush=True)

    uniq = sorted({s for rows in benches.values() for _, smi, _ in rows for s in smi})
    print('unique bench candidates', len(uniq), flush=True)
    F = {}
    rows_out = []
    for i, s in enumerate(uniq):
        f = feats(s)
        F[s] = f
        rows_out.append(dict(smiles=s, key=key14(s), feat_ok=f is not None))
        if i % 5000 == 0 and i:
            print(f'  scored {i}/{len(uniq)} t={time.monotonic()-t0:.0f}s', flush=True)
    ok = [s for s in uniq if F[s] is not None]
    prob = dict(zip(ok, model.predict_proba(np.stack([F[s] for s in ok]))[:, 1]))
    df = pd.DataFrame(rows_out)
    df['p_np'] = [float(prob.get(s, np.nan)) for s in df.smiles]
    df['in_table'] = [k in table for k in df.key]
    df['in_scorer_table'] = [k in scorer_table for k in df.key]
    df.to_parquet(W / 'r14n_npx_cache.parquet', index=False)
    with open(W / 'r14n_npx_train.json', 'w') as fh:
        json.dump(info, fh, indent=2)
    pickle.dump(model, open(W / 'r14n_npx_model.pkl', 'wb'))
    print('cached', len(df), 'in_table', int(df.in_table.sum()), 'unscored', int(df.p_np.isna().sum()),
          f't={time.monotonic()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
