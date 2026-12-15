"""Replay NPX and E180X on the 12 real visible lists with real p_np / in_table.

The 12 real lists are the p524 smoke run (validation_note: overlaps training, so the
scores here are exposure counts, not accuracy). We compute p_np from the rebuilt
classifier and in_table from the decoded table, then:
  * count NPX rank-1 fires over the LEAD knob,
  * reproduce the deployed full npx_reorder change count,
  * count tier A / B / C exposure,
  * count how many top-1s E180X would move.
Writes work/r14n_real12.json and prints a table.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

import r14n_npx_build as B
import r14n_npx_price as P

RDLogger.DisableLog('rdApp.*')
R = Path(__file__).resolve().parents[2]
O = R / 'analysis/deepseek/p524_kaggle_out'
W = R / 'analysis/deepseek/work'


def read(name):
    d = pd.read_csv(O / name, dtype=str, keep_default_na=False)
    return {m: [s for s in v.split(';') if s] for m, v in zip(d.molecule_id, d.smiles)}


def main():
    cache = pd.read_parquet(W / 'r14n_npx_cache.parquet').set_index('smiles')
    model = pd.read_pickle(W / 'r14n_npx_model.pkl') if (W / 'r14n_npx_model.pkl').exists() else None

    before = read('submission_pre_npx.csv')
    real = {m: c for m, c in before.items() if len(c) >= 5}
    print('rows', len(before), 'real lists (>=5 cands)', len(real), flush=True)

    # tables
    natdf = pd.read_parquet(R / 'analysis/deepseek/p524_kaggle_out/natural_product_knowledge_table/natural_products.parquet',
                            columns=['ik14', 'scorer_key'])
    pm = pd.read_parquet(R / 'ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet')
    natural = set(natdf.ik14.dropna()) | set(natdf.scorer_key.dropna()) | set(pm.loc[pm.src >= 2, 'key'].dropna())
    t = pd.read_parquet(R / 'data/train.parquet', columns=['ingest_lib', 'inchikey14']).drop_duplicates()
    e180 = set(t.loc[t.ingest_lib == 'enveda-180', 'inchikey14'].dropna())
    other = set(t.loc[~t.ingest_lib.isin(['enveda-180', 'enveda-np-examples']), 'inchikey14'].dropna())
    c0 = set(pm.loc[pm.src == 1, 'key'].dropna()) - natural - e180 - other

    uniq = sorted({s for c in real.values() for s in c})
    keys = {s: B.key14(s) for s in uniq}
    miss = [s for s in uniq if s not in cache.index]
    F = {s: B.feats(s) for s in miss}
    ok = [s for s in miss if F[s] is not None]
    prob = {}
    if ok and model is not None:
        prob = dict(zip(ok, model.predict_proba(np.stack([F[s] for s in ok]))[:, 1]))
    p_of, tab_of = {}, {}
    for s in uniq:
        if s in cache.index and not pd.isna(cache.loc[s, 'p_np']):
            p_of[s] = float(cache.loc[s, 'p_np'])
        else:
            p_of[s] = float(prob[s]) if s in prob else None
        tab_of[s] = keys[s] in natural
    print('unique candidates', len(uniq), 'model-scored', len(prob), 'p_none', sum(v is None for v in p_of.values()), flush=True)

    def keytab(k):
        if k is None:
            return 'none'
        if k in e180 and k not in natural:
            return 'A'
        if k in other and k not in e180 and k not in natural:
            return 'B'
        if k in c0:
            return 'C0'
        if k in natural:
            return 'nat'
        return 'free'

    # per-list profile
    prof = []
    for m, c in real.items():
        p = [p_of[s] for s in c]
        tab = [tab_of[s] for s in c]
        prof.append(dict(mid=m, n=len(c), p0=p[0], tab0=tab[0], pmin=min(x for x in p if x is not None) if any(x is not None for x in p) else None,
                         alts=[i for i in range(1, min(25, len(c))) if tab[i] and p[i] is not None and p[i] > 0.6][:3],
                         tiers=[keytab(keys[s]) for s in c]))
    pdf = pd.DataFrame([{kk: (vv if kk != 'alts' else len(vv)) for kk, vv in d.items()} for d in prof])
    print(pdf[['mid', 'n', 'p0', 'tab0', 'alts']].to_string(index=False), flush=True)
    print('p0 below 0.02:', int((pdf.p0 < 0.02).sum()), 'below 0.10:', int((pdf.p0 < 0.10).sum()), flush=True)
    print('leader tab0:', pdf.tab0.value_counts().to_dict(), flush=True)

    # LEAD sweep with alt depth 5, altmin 0.6
    sweep = []
    for lead in (0.02, 0.05, 0.10, 0.20, 0.30, 0.50):
        f = 0
        for d in prof:
            c = real[d['mid']]
            p = [p_of[s] for s in c]
            tab = [tab_of[s] for s in c]
            if p[0] is not None and p[0] < lead and not tab[0] and d['alts']:
                f += 1
        sweep.append(dict(lead=lead, fires_12=f, rate=round(f / len(real), 3), on_400=round(400 * f / len(real), 1)))
    print(pd.DataFrame(sweep).to_string(index=False), flush=True)

    # full deployed npx_reorder change count (lam .35 gamma 1.5 lead .02 alt .6 depth 5)
    npx_changed = npx_top1 = 0
    for m, c in real.items():
        p = [p_of[s] for s in c]
        tab = [tab_of[s] for s in c]
        order = P.full_reorder(p, tab, len(c))
        if order != list(range(len(c))):
            npx_changed += 1
        if order[0] != 0:
            npx_top1 += 1
    print('deployed npx_reorder changed', npx_changed, 'of', len(real), 'top1_moved', npx_top1, flush=True)

    # tier exposure counts (candidate-level) and top-1 tier
    tier_counts = {}
    for s in uniq:
        tier_counts[keytab(keys[s])] = tier_counts.get(keytab(keys[s]), 0) + 1
    print('candidate tiers', tier_counts, flush=True)
    lead_tiers = [keytab(keys[c[0]]) for c in real.values()]
    print('leader tiers', pd.Series(lead_tiers).value_counts().to_dict(), flush=True)

    out = dict(lists=len(real), candidates=len(uniq), model_scored=len(prob),
               sweep=sweep, npx_changed=npx_changed, npx_top1_moved=npx_top1,
               tiers=tier_counts, leader_tiers=pd.Series(lead_tiers).value_counts().to_dict(),
               p0=[d['p0'] for d in prof], tab0=[d['tab0'] for d in prof])
    (W / 'r14n_real12.json').write_text(json.dumps(out, indent=2, default=str) + '\n')


if __name__ == '__main__':
    main()
