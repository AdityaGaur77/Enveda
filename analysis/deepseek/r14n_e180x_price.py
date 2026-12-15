"""R14_NPX step 3: price an E180X tier C (no NP source + drug-like), per bench.

Writes work/r14n_e180x.json and prints the table.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

RDLogger.DisableLog('rdApp.*')
ROOT = Path(__file__).resolve().parents[2]
W = ROOT / 'analysis/deepseek/work'
NAT = ROOT / 'analysis/deepseek/p524_kaggle_out/natural_product_knowledge_table/natural_products.parquet'
POOL = ROOT / 'ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet'


def key14(s):
    try:
        m = Chem.MolFromSmiles(s)
        return (Chem.MolToInchiKey(m)[:14] or None) if m is not None else None
    except Exception:
        return None


def tiers():
    t = pq.read_table(ROOT / 'data/train.parquet', columns=['ingest_lib', 'inchikey14']).to_pandas().drop_duplicates()
    e180 = set(t.loc[t.ingest_lib == 'enveda-180', 'inchikey14'].dropna())
    other = set(t.loc[~t.ingest_lib.isin(['enveda-180', 'enveda-np-examples']), 'inchikey14'].dropna())
    nat = set(pq.read_table(POOL, columns=['key', 'src']).to_pandas().query('src >= 2')['key'].dropna())
    n = pd.read_parquet(NAT, columns=['ik14', 'scorer_key'])
    nat |= set(n.ik14.dropna()) | set(n.scorer_key.dropna())
    pm = pq.read_table(POOL, columns=['key', 'smiles', 'n_heavy', 'mass', 'src']).to_pandas()
    a = e180 - nat
    b = (other - e180) - nat
    pool_only = pm[(pm.src == 1) & (~pm.key.isin(nat)) & (~pm.key.isin(e180)) & (~pm.key.isin(other))]
    c0 = pool_only[(pool_only.n_heavy >= 12) & (pool_only.n_heavy <= 45) &
                   (pool_only.mass >= 150) & (pool_only.mass <= 700)]
    info = dict(e180=len(e180), other=len(other), natural=len(nat), tier_a=len(a), tier_b=len(b),
                pool_src1=len(pool_only), tier_c0=len(c0))
    return a, b, c0, pm, info


DRUG = dict(mw=(180, 600), logp=(-1.5, 5.0), hbd=6, hba=12, rot=12, rings=(1, 12), fsp3=0.15)


def drug_like(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return False
    mw = Descriptors.MolWt(m)
    logp = Descriptors.MolLogP(m)
    return (DRUG['mw'][0] <= mw <= DRUG['mw'][1] and DRUG['logp'][0] <= logp <= DRUG['logp'][1]
            and rdMolDescriptors.CalcNumHBD(m) <= DRUG['hbd']
            and rdMolDescriptors.CalcNumHBA(m) <= DRUG['hba']
            and rdMolDescriptors.CalcNumRotatableBonds(m) <= DRUG['rot']
            and DRUG['rings'][0] <= rdMolDescriptors.CalcNumRings(m) <= DRUG['rings'][1]
            and rdMolDescriptors.CalcFractionCSP3(m) >= DRUG['fsp3'])


def load_benches():
    out = {}
    rows = []
    for k in (0, 1, 2):
        d = pd.read_parquet(ROOT / f'work/out_v69-fair{k}/rank_rows.parquet',
                            columns=['mid', 'smiles', 'sub_rank', 'is_truth'])
        d = d[d.sub_rank <= 25].sort_values(['mid', 'sub_rank'])
        for mid, g in d.groupby('mid'):
            rows.append((str(mid), [str(s) for s in g.smiles],
                         next((i for i, f in enumerate(g.is_truth) if int(f)), None)))
    out['v69fair'] = rows
    c = pd.read_parquet(W / 'web1208_v69_cands.parquet')
    c['final_rank'] = pd.to_numeric(c.final_rank, errors='coerce')
    rows = []
    for qk, g in c.sort_values(['qk', 'final_rank']).groupby('qk', sort=False):
        rows.append((str(qk), [str(s) for s in g.smiles],
                     next((i for i, f in enumerate(g.is_truth) if int(f)), None)))
    out['web1208v69'] = rows
    return out


def rr(r):
    return 1.0 / r if r > 0 else 0.0


def reorder(smis, keys, a, b, c, order_tiers):
    fa = [k is not None and k in a for k in keys]
    fb = [k is not None and k not in a and k in b for k in keys]
    fc = [k is not None and k not in a and k not in b and k in c for k in keys]
    if not any(fa) and not any(fb) and not any(fc):
        return list(range(len(smis))), 0
    idx = list(range(len(smis)))
    head = [] if fa[0] else [0]
    rest = idx[1:] if head else idx
    groups = []
    for t in order_tiers:
        if t == 'c':
            groups.append([i for i in rest if fc[i]])
        elif t == 'b':
            groups.append([i for i in rest if fb[i]])
        else:
            groups.append([i for i in rest if fa[i]])
    free = [i for i in rest if not fa[i] and not fb[i] and not fc[i]]
    order = head + free + [i for g in groups for i in g]
    changed = sum(1 for x, y in zip(order, idx) if x != y)
    return order, changed


def price(rows, a, b, c, order_tiers):
    d = np.zeros(len(rows))
    changed = demoted_truth = demoted_total = 0
    top1 = 0
    for k, (mid, smis, t) in enumerate(rows):
        keys = [key14(s) for s in smis]
        order, ch = reorder(smis, keys, a, b, c, order_tiers)
        changed += ch > 0
        demoted_total += ch
        if t is not None:
            old = t + 1
            new = order.index(t) + 1
            d[k] = rr(new) - rr(old)
            if new > old:
                demoted_truth += 1
            if old == 1 and new != 1:
                top1 += 1
    return dict(dmrr=float(d.mean()), changed_lists=int(changed), entry_moves=int(demoted_total),
                truth_demoted=int(demoted_truth), top1_moved=int(top1))


def main():
    a, b, c0, pm, info = tiers()
    c0keys = set(c0.key)
    benches = load_benches()
    results = dict(info=info, benches={})
    # drug-like tier C restricted to bench candidates (runtime-computable)
    for name, rows in benches.items():
        smis = sorted({s for _, ss, _ in rows for s in ss})
        dl = {s for s in smis if key14(s) in c0keys and drug_like(s)}
        ckeys = {key14(s) for s in dl}
        n_truth_c = sum(1 for _, ss, t in rows if t is not None and key14(ss[t]) in ckeys)
        r = dict(
            tier_c_candidates=len(dl),
            lists_with_c=sum(1 for _, ss, _ in rows if any(key14(s) in ckeys for s in ss)),
            truths_in_c=n_truth_c,
            truths_in_a=sum(1 for _, ss, t in rows if t is not None and key14(ss[t]) in a),
            truths_in_b=sum(1 for _, ss, t in rows if t is not None and key14(ss[t]) in b),
            ab=price(rows, a, b, set(), ('b', 'a')),
            abc_mild=price(rows, a, b, ckeys, ('c', 'b', 'a')),
            abc_strong=price(rows, a, b, ckeys, ('b', 'a', 'c')),
            abc_nodrug_mild=price(rows, a, b, c0keys, ('c', 'b', 'a')),
            abc_nodrug_strong=price(rows, a, b, c0keys, ('b', 'a', 'c')),
        )
        results['benches'][name] = r
        print(name, json.dumps(r, indent=2), flush=True)
    (W / 'r14n_e180x.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
