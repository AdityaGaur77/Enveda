"""R10_POLICY diagnostics: decompose the absent-bucket rescue (CP-100 prefilter vs fused-rank
competition) and the slot distribution; keep1 present new-rank distribution."""
import json
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import measure_policy as M  # noqa: E402

tc = json.load(open(os.path.join(HERE, 'pool_tckeys.json')))
uni = M.load_universe(tc)
evals = [M.evaluate_query(u) for u in uni]
inpref = [e['inpref'] for e in evals]
out = {}
for pol in M.POLICIES:
    slot_ct = Counter()
    pre100 = 0
    rescued = 0
    for e, ip in zip(evals, inpref):
        if not ip:
            continue
        if e[pol]['absent_in']:
            rescued += 1
            slot_ct[e[pol].get('absent_slot') or e[pol].get('absent_rank')] += 1
    out[pol] = dict(rescued=rescued, n_ip=int(sum(inpref)), slots=dict(slot_ct))
# CP-100 prefilter survival among in-prefix absent configs (slots246 acceptance implies survival;
# measure survival directly):
surv = 0
for u, ip in zip(uni, inpref):
    if not ip:
        continue
    rest = [i for i in M.builder_order(u, u) if i != u['t']]
    absent_list = rest[:25]
    zsetA, sA, nLA, topA = M.deep_stage(u, absent_list)
    if u['t'] in topA:
        surv += 1
n_ip = int(sum(inpref))
print(f'in-prefix {n_ip}: truth survives the CP-top-100 prefilter in the absent config: {surv} ({surv / n_ip:.3f})')
for pol in M.POLICIES:
    d = out[pol]
    print(f"{pol:9s} rescued {d['rescued']}/{d['n_ip']} = {d['rescued'] / d['n_ip']:.3f}  slots {d['slots']}")
# keep1 present new-rank distribution
nr = Counter(e['keep1']['present_new_rank'] for e, ip in zip(evals, inpref) if ip)
print('keep1 present truth new-rank dist (None = cut):', dict(sorted(nr.items(), key=lambda kv: (kv[0] is None, kv[0]))))
# slots246 present: accepted inserts per query distribution
na = Counter(e['slots246']['n_acc'] for e, ip in zip(evals, inpref) if ip)
print('slots246 accepted-insert count dist (present, in-prefix):', dict(na))
json.dump(dict(cp100_survival=surv / n_ip, rescue=out),
          open(os.path.join(HERE, 'diagnose.json'), 'w'), indent=1, default=int)
