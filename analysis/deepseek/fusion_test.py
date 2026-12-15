"""Offline fusion test on the visible-400 stand-in.

Every 0.511-class notebook runs the SAME frozen 59-cell bundle (sha1 6b2d1bd66ab5 on the decoded
JSON), so two "different public pipelines" differ only in their visible post-pipeline cells. This
script measures what fusing two such lines can buy, using saved 400-row submission files from
different rank-1 writer sets, scored against the known annotations of the visible test
(work/validation_intel/visible_test_truth.parquet).

CAVEAT (stated in the report): the visible 400 is a train-duplicated subset of enveda-180, so the
ABSOLUTE accuracy here is optimistic and is NOT a leak-free number. What is leak-free-ish is the
DISAGREEMENT structure between lines: it depends on which writer fires, not on whether the
annotation was memorised. Treat every number here as comparative.

Run: py -3.14 -X utf8 analysis/deepseek/fusion_test.py
"""
import os
import sys
import io
import itertools

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')

R = r'C:\Users\adity\Downloads\Enveda'
TRUTH = os.path.join(R, 'work', 'validation_intel', 'visible_test_truth.parquet')
CACHE_P = r'C:\Users\adity\AppData\Local\Temp\opencode\ik_cache.csv'

LINES = {
    'v29_base':    os.path.join(R, 'work', 'out_base_v29', 'submission.csv'),
    'phys_smoke':  os.path.join(R, 'work', 'phys_smoke', 'submission.csv'),
    'phys_e004':   os.path.join(R, 'work', 'phys_smoke', 'submission_e004_control.csv'),
    'phys_e006':   os.path.join(R, 'work', 'phys_smoke', 'submission_e006_control.csv'),
    'phys_prnrl':  os.path.join(R, 'work', 'phys_smoke', 'submission_pre_neural.csv'),
    'nn480_v2np':  os.path.join(R, 'work', 'klogs', 'casmi26-nn480-v2np', 'submission.csv'),
    'mist_cell':   os.path.join(R, 'work', 'mist_cell_test', 'submission.csv'),
    'mist_pre':    os.path.join(R, 'work', 'mist_cell_test', 'submission_pre_mist.csv'),
    'v52_frag10':  os.path.join(R, 'work', 'sub_casmi26-v52-frag10', 'submission.csv'),
    'v54_check':   os.path.join(R, 'work', 'sub_casmi26-v54-check', 'submission.csv'),
}

truth = pd.read_parquet(TRUTH)
want = truth.groupby('molecule_id')['inchikey14'].agg(lambda s: set(str(x) for x in s))
print('molecules with annotation:', len(want))

cache = {}
if os.path.exists(CACHE_P):
    c = pd.read_csv(CACHE_P, dtype=str, keep_default_na=False)
    cache = dict(zip(c.smiles, c.ik14))


def ik(s):
    v = cache.get(s)
    if isinstance(v, str):
        return v
    try:
        m = Chem.MolFromSmiles(s)
        v = Chem.MolToInchiKey(m).split('-')[0] if m is not None else ''
    except Exception:
        v = ''
    cache[s] = v
    return v


def load(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    out = {}
    for mid, smi in df.itertuples(index=False):
        out[mid] = [ik(s) for s in smi.split(';') if s]
    return out


lines = {}
for name, p in LINES.items():
    if not os.path.exists(p):
        print('missing', name, p)
        continue
    d = load(p)
    if len(d) != 400:
        print('skip (not 400 rows):', name, len(d))
        continue
    lines[name] = d
mids = sorted(want.index)
print('lines:', list(lines))


def ranks(lst):
    """rank of first truth (1-based) per molecule; 0 if absent."""
    out = {}
    for mid in mids:
        w = want.get(mid) or set()
        keys = lines_cur.get(mid, [])
        pos = [i + 1 for i, k in enumerate(keys) if k in w]
        out[mid] = pos[0] if pos else 0
    return out


def mrr(rs):
    return float(np.mean([1.0 / r if r else 0.0 for r in rs.values()]))


def top1(rs):
    return float(np.mean([1.0 if r == 1 else 0.0 for r in rs.values()]))


def in25(rs):
    return float(np.mean([1.0 if r else 0.0 for r in rs.values()]))


scores = {}
print('\n== each line alone (visible-400, leaky absolute) ==')
print('%-12s %6s %6s %6s' % ('line', 'r1', 'mrr25', 'in25'))
for name, d in lines.items():
    lines_cur = d
    rs = ranks(d)
    scores[name] = rs
    print('%-12s %6.3f %6.3f %6.3f' % (name, top1(rs), mrr(rs), in25(rs)))

names = list(lines)
N = len(mids)
print('\n== pairwise rank-1 agreement (same InChIKey14 at slot 0) ==')
print('%-12s %-12s %6s %6s %6s %6s %8s' % ('A', 'B', 'agree', 'Aonly', 'Bonly', 'bothwrong', 'oracle_d'))
pairs = []
for a, b in itertools.combinations(names, 2):
    ra, rb = scores[a], scores[b]
    agree = sum(1 for m in mids if lines[a][m][:1] == lines[b][m][:1] and lines[a][m][:1])
    a_only = sum(1 for m in mids if ra[m] == 1 and rb[m] != 1)
    b_only = sum(1 for m in mids if rb[m] == 1 and ra[m] != 1)
    both_w = sum(1 for m in mids if ra[m] != 1 and rb[m] != 1)
    oracle = sum(1 for m in mids if ra[m] == 1 or rb[m] == 1)
    base = sum(1 for m in mids if ra[m] == 1)
    pairs.append((a, b, agree, a_only, b_only, oracle - base))
    print('%-12s %-12s %6.3f %6d %6d %6d %+8d' % (a, b, agree / N, a_only, b_only, both_w, oracle - base))

print('\n== fusion rules, all line pairs (d rank-1 count over 400; *0.003125 = public-score equivalent) ==')


def rrf(listA, listB, off=3.0, wa=1.0, wb=1.0, topn=25):
    sc = {}
    for i, k in enumerate(listA):
        if k:
            sc[k] = sc.get(k, 0.0) + wa / (off + i)
    for i, k in enumerate(listB):
        if k:
            sc[k] = sc.get(k, 0.0) + wb / (off + i)
    order = sorted(sc.items(), key=lambda kv: -kv[1])
    return [k for k, _ in order][:topn]


def eval_order(order_by_mol):
    rs = {}
    for m in mids:
        w = want.get(m) or set()
        pos = [i + 1 for i, k in enumerate(order_by_mol.get(m, [])) if k in w]
        rs[m] = pos[0] if pos else 0
    return top1(rs), mrr(rs), in25(rs)


rows = []
for a, b in itertools.combinations(names, 2):
    ra, rb = scores[a], scores[b]
    # rule 1: rank-1 vote - if both lines name the same candidate and base is wrong, promote it (no-op when they agree with base)
    vote = {m: (lines[a][m] if lines[a][m][:1] == lines[b][m][:1] and lines[a][m][:1] else lines[a][m])
            for m in mids}
    # rule 2: RRF over the two full lists
    fused = {m: rrf(lines[a][m], lines[b][m]) for m in mids}
    r1v = sum(1 for m in mids if ra[m] == 1)  # vote keeps base rank-1 by construction here
    r1f, mrrf, in25f = eval_order(fused)
    base_r1 = sum(1 for m in mids if ra[m] == 1)
    oracle = sum(1 for m in mids if ra[m] == 1 or rb[m] == 1)
    rows.append(dict(A=a, B=b, d_rrf=round(r1f * N - base_r1, 1), d_oracle=oracle - base_r1,
                     rrf_r1=round(r1f, 4), rrf_mrr=round(mrrf, 4),
                     base_mrr=round(mrr(ra), 4)))
F = pd.DataFrame(rows).sort_values('d_rrf', ascending=False)
print(F.to_string(index=False))

print('\n== best-of-k oracle ceiling, 3-line sets ==')
best = None
for trio in itertools.combinations(names, 3):
    orc = sum(1 for m in mids if any(scores[t][m] == 1 for t in trio))
    base = max(sum(1 for m in mids if scores[t][m] == 1) for t in trio)
    if best is None or orc - base > best[3]:
        best = (trio, orc, base, orc - base)
print('best trio', best[0], 'oracle r1', best[1], '/400  best-single', best[2], ' ceiling +', best[3])
for trio in itertools.combinations(names, 3):
    orc = sum(1 for m in mids if any(scores[t][m] == 1 for t in trio))
    fused = {m: rrf(lines[trio[0]][m], rrf(lines[trio[1]][m], lines[trio[2]][m])) for m in mids}
    r1f, mrrf, _ = eval_order(fused)
    print('trio %-34s oracle_r1=%3d  rrf_r1=%.3f  rrf_mrr=%.4f' %
          ('+'.join(trio), orc, r1f, mrrf))
