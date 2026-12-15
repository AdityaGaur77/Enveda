"""Pull the grid rows that matter for the probe decision: altmin 0.6, keep in_table, depth 5 vs 10,
plus the altmin 0.4 variants, per bench."""
import pandas as pd

d = pd.read_csv('analysis/deepseek/work/r14n_npx_grid.csv')
sel = d[(d.drop_in_table == False) & (d.depth.isin([5, 10])) & (d.altmin.isin([0.4, 0.6]))]
print(sel.to_string(index=False))
print()
npc = None
import json
j = json.load(open('analysis/deepseek/work/r14n_npc_price.json'))
for g in j['grid']:
    if g['drop_in_table'] is False and g['depth'] in (5, 10) and g['altmin'] in (0.4, 0.6):
        print('bench_npc', g)
