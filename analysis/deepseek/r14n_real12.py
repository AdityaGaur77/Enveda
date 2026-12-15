"""R14_NPX: what the deployed NPX and E180X stages actually do on the only real
shipped candidate lists in the repo (the p524 12-molecule smoke run).

Scores the 300 real candidates with the refit classifier, then replays:
  - NPX rank-1 gate over the LEAD sweep (the p531nx probe),
  - the full npx_reorder (rank-1 + ranks 2-25 tail),
  - the E180X tier-A/B reorder,
and counts tier-C exposure.

Writes work/r14n_real12.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

import r14n_npx_build as B

RDLogger.DisableLog('rdApp.*')
R = Path(__file__).resolve().parents[2]
O = R / 'analysis/deepseek/p524_kaggle_out'
W = R / 'analysis/deepseek/work'
POOL = R / 'ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet'
NAT = O / 'natural_product_knowledge_table/natural_products.parquet'
TRAIN = R / 'data/train.parquet'


def read(name):
    d = pd.read_csv(O / name, dtype=str, keep_default_na=False)
    return {m: [s for s in v.split(';') if s] for m, v in zip(d.molecule_id, d.smiles)}


def key14(s):
    try:
        m = Chem.MolFromSmiles(s)
        return (Chem.MolToInchiKey(m)[:14] or None) if m is not None else None
    except Exception:
        return None


def main():
    import pickle
    model = pickle.load(open(W / 'r14n_npx_model.pkl', 'rb'))
    cache = pd.read_parquet(W / 'r14n_npx_cache.parquet').set_index('smiles')

    before = read('submission_pre_npx.csv')
    e180 = read('submission_pre_e180x.csv')
    real = [m for m in before if len(before[m]) >= 5]
    print('rows', len(before), 'real lists', len(real), flush=True)

    # ---- table keys (exact deployed definition) ----
    t = pq.read_table(TRAIN, columns=['ingest_lib', 'inchikey14']).to_pandas().drop_duplicates()
    e180k = set(t.loc[t.ingest_lib == 'enveda-180', 'inchikey14'].dropna())
    np_ex = set(t.loc[t.ingest_lib == 'enveda-np-examples', 'inchikey14'].dropna())
    othk = set(t.loc[~t.ingest_lib.isin(['enveda-180', 'enveda-np-examples']), 'inchikey14'].dropna())
    pm = pq.read_table(POOL, columns=['key', 'src']).to_pandas()
    nat = set(pm.loc[pm['src'] >= 2, 'key'].dropna())
    npt = pd.read_parquet(NAT, columns=['ik14', 'scorer_key'])
    nat |= set(npt.ik14.dropna()) | set(npt.scorer_key.dropna())
    table = set(npt.ik14.dropna()) | np_ex | nat
    tier_a = e180k - nat
    tier_b = (othk - e180k) - nat
    c0 = set(pm.loc[pm['src'] == 1, 'key'].dropna()) - nat - e180k - othk

    uniq = sorted({s for m in real for s in before[m]})
    F = {s: B.feats(s) for s in uniq}
    ok = [s for s in uniq if F[s] is not None]
    prob = dict(zip(ok, model.predict_proba(np.stack([F[s] for s in ok]))[:, 1]))
    keyof = {s: key14(s) for s in uniq}
    p_of = {s: (float(prob[s]) if s in prob else None) for s in uniq}
    tab_of = {s: (keyof[s] in table) for s in uniq}
    a_of = {s: (keyof[s] in tier_a) for s in uniq}
    b_of = {s: (keyof[s] in tier_b) for s in uniq}
    c_of = {s: (keyof[s] in c0) for s in uniq}

    print('scored', len(uniq), 'in_table', sum(tab_of.values()),
          'in A', sum(a_of.values()), 'in B', sum(b_of.values()), 'in C0', sum(c_of.values()), flush=True)

    # ---- NPX rank-1 gate per list ----
    out = {'lists': {}, 'lead_sweep': [], 'tier_c_candidates': sum(c_of.values())}
    for m in real:
        smis = before[m]
        p = [p_of[s] for s in smis]
        tab = [tab_of[s] for s in smis]
        rec = dict(n=len(smis), p0=round(p[0], 6) if p[0] is not None else None,
                   tab0=tab[0], n_in_table=sum(tab),
                   alts_in_table_p_gt_06=sum(1 for i in range(1, len(smis)) if tab[i] and p[i] is not None and p[i] > 0.60))
        out['lists'][m] = rec
    for lead in (0.02, 0.05, 0.10, 0.20, 0.30, 0.50):
        fires = 0
        for m in real:
            smis = before[m]
            p = [p_of[s] for s in smis]
            tab = [tab_of[s] for s in smis]
            if p[0] is None or not (p[0] < lead) or tab[0]:
                continue
            if any(tab[i] and p[i] is not None and p[i] > 0.60 for i in range(1, min(5, len(smis)))):
                fires += 1
        out['lead_sweep'].append(dict(lead=lead, fires_12=fires, on_400=round(400 * fires / len(real), 1)))
    print(pd.DataFrame(out['lead_sweep']).to_string(index=False), flush=True)

    # ---- full npx_reorder vs before (no truth labels exist for the hidden, so count moves) ----
    def full_reorder(p, tab, n, lam=0.35, gamma=1.5):
        import math
        order = list(range(n))
        if n >= 2 and p[0] is not None and p[0] < 0.02 and not tab[0]:
            alt = [i for i in range(1, min(5, n)) if tab[i] and p[i] is not None and p[i] > 0.60]
            if alt:
                j = alt[0]
                order = [j, 0] + [i for i in range(1, n) if i != j]

        def logit(x):
            if x is None:
                return 0.0
            x = min(max(float(x), 1e-6), 1 - 1e-6)
            return max(-4, min(4, math.log(x / (1 - x))))
        rest = sorted(order[1:], key=lambda i: (-(-gamma * math.log(i + 1) + lam * logit(p[i])), i))
        return [order[0]] + rest

    changed = top1 = 0
    for m in real:
        smis = before[m]
        new = full_reorder([p_of[s] for s in smis], [tab_of[s] for s in smis], len(smis))
        if new != list(range(len(smis))):
            changed += 1
        if new[0] != 0:
            top1 += 1
    out['npx_full'] = dict(changed_lists=changed, top1_moved=top1, of=len(real))
    print('NPX full reorder:', out['npx_full'], flush=True)

    # ---- E180X A/B reorder vs pre_npx input ----
    def ex_reorder(smis):
        n = len(smis)
        fa = [a_of[s] for s in smis]
        fb = [b_of[s] for s in smis]
        if not any(fa) and not any(fb):
            return list(range(n))
        head = [] if fa[0] else [0]
        rest = list(range(1, n)) if not head else list(range(n))
        if head:
            rest = list(range(1, n))
        free = [i for i in rest if not fa[i] and not fb[i]]
        gb = [i for i in rest if fb[i]]
        ga = [i for i in rest if fa[i]]
        return head + free + gb + ga

    changed = top1 = 0
    for m in real:
        smis = before[m]
        new = ex_reorder(smis)
        if new != list(range(len(smis))):
            changed += 1
        if new and new[0] != 0:
            top1 += 1
    out['e180x_ab'] = dict(changed_lists=changed, top1_moved=top1, of=len(real))
    print('E180X A/B:', out['e180x_ab'], flush=True)

    # E180X with tier C appended (mild: free, then C, then B, then A)
    out['tier_c_in_real_lists'] = sum(1 for m in real if any(c_of[s] for s in before[m]))
    (W / 'r14n_real12.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out['lists'], indent=1), flush=True)


if __name__ == '__main__':
    main()
