"""Bench construction: src composition, truth popularity percentile, top-2 rival sources."""
import json

import numpy as np

D = r"C:/Users/adity/Downloads/Enveda/work/r1bench"
bench = json.load(open(D + "/bench_npc.json"))
src = {}
t_below_all = 0
t_pop_rank = []
r12_src = {}
for m in bench:
    cs = m["cands"]
    for c in cs:
        src[c.get("src", "?")] = src.get(c.get("src", "?"), 0) + 1
    pops = [c["pop"] for c in cs]
    ti = next(i for i, c in enumerate(cs) if c["truth"])
    tp = pops[ti]
    if all(tp <= p for i, p in enumerate(pops) if i != ti):
        t_below_all += 1
    t_pop_rank.append(sum(1 for i, p in enumerate(pops) if i != ti and p > tp) / (len(pops) - 1))
    order = sorted(range(len(cs)), key=lambda i: -pops[i])
    top2 = [cs[i]["src"] for i in order[:2]]
    for s_ in set(top2):
        r12_src[s_] = r12_src.get(s_, 0) + 1
print("cand src composition:", src)
print("truth below ALL rivals on pop: %d/%d = %.3f" % (t_below_all, len(bench), t_below_all / len(bench)))
print("truth pop percentile within own list: median %.3f mean %.3f" % (np.median(t_pop_rank), np.mean(t_pop_rank)))
print("pop-order top-2 src share (molecules where src appears in the 2 most popular):", r12_src)
