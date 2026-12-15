"""AN_GEN oracle: the ceiling of ANY product-ranking improvement, generation held fixed.

Per query: if the truth was generated, insert the truth-product FIRST (output rank 2) and keep the
shipped tier picks behind it; else keep the shipped picks.  This is the best 'generation + a perfect
ranker' can do on this bench, because the analog score itself is what every real arm uses.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
W = ROOT / 'analysis/deepseek/work'
Q = 796 / 897
POS = (2, 4, 6, 8, 10)


def merged_rank_first(base_keys, new_entries, positions, truth, truth_ident):
    tgt = None
    ib = j = 0
    for pos in range(1, 26):
        if j < len(new_entries) and positions[j] == pos:
            e = new_entries[j]
            if isinstance(e, tuple):
                hit = e[2] == truth_ident
            else:
                hit = e == truth
            if hit and tgt is None:
                tgt = pos
            j += 1
        elif ib < len(base_keys):
            if base_keys[ib] == truth and tgt is None:
                tgt = pos
            ib += 1
        else:
            break
    return tgt


def rank_metrics(r):
    r = np.asarray(r, float)
    m5 = np.where(r <= 5, 1 / (2 * np.maximum(r, 1)), 0.0)
    return dict(top5=float(np.mean(r <= 5)), mrr5=float(m5.mean()),
                gain=float(0.4 * Q * m5.mean()))


for sc in ('warm', 'cold', 'colder'):
    res = json.load(open(W / f'an_gen_{sc}.json'))
    rx = pd.DataFrame(res['reach']).set_index('key') if res['reach'] else pd.DataFrame()
    gen_keys = set(rx.index[rx.truth_generated]) if len(rx) else set()
    wide = pd.DataFrame(res['rows']).set_index('key')
    oracle, shipped = [], []
    for key, w in wide.iterrows():
        shipped.append(float(w.shipped_cos4) if pd.notna(w.shipped_cos4) else np.nan)
        if key in gen_keys and np.isfinite(shipped[-1]):
            # truth-product promoted to the front; shipped tier picks follow (deduped by assumption)
            oracle.append(2.0)                      # truth-product at output rank 2
        else:
            oracle.append(shipped[-1])
    o, s = np.array(oracle, float), np.array(shipped, float)
    so, ss = rank_metrics(o), rank_metrics(s)
    n_gen = len(gen_keys)
    print(f'{sc:7s} oracle-gen5 mrr5 {so["mrr5"]:.5f} (gain {so["gain"]:+.5f}) vs shipped '
          f'{ss["mrr5"]:.5f} ({ss["gain"]:+.5f})  ->  d mrr5 {so["mrr5"] - ss["mrr5"]:+.5f}  '
          f'd headline {0.4 * Q * (so["mrr5"] - ss["mrr5"]):+.5f}  (n generated {n_gen})')
