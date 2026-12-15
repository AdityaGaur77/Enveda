"""Validate the baseline composite against the project's published numbers:
an_swap.md: MRR 0.649 (stock GL) / 0.663 (ftA) on the GL-covered 655;
ideas3_dsv4f.md: 0.66238 (ftA-covered 655; fit 0.65799 / test 0.66662 by md5 halves).
MRR@25 over each population's molecules, truth rank from the composite over ALL candidates, ties by smiles.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r5bench_base as B

bench = B.load_bench()
sc, gl, ftA = B.load_signals()
lists = B.baseline_lists(bench, sc, gl)


def mrr(population, fused_key='fused'):
    tot, n = 0.0, 0
    for mid in population:
        L = lists[mid]
        order = sorted(L['fused'], key=lambda s: (-L['fused'][s], s))
        rank = next((i + 1 for i, s in enumerate(order) if s == L['truth']), None)
        if rank is not None and rank <= 25:
            tot += 1.0 / rank
        n += 1
    return tot / n, n


gl_cov = [m['mid'] for m in bench if lists[m['mid']]['has_gl']]
ftA_cov = [m['mid'] for m in bench if any(v is not None for v in (ftA.get(m['mid']) or {}).values())]
fit_cov = [m for m in ftA_cov if B.md5_half(m) == 'fit']
test_cov = [m for m in ftA_cov if B.md5_half(m) == 'test']

for name, pop in (('stock-covered', gl_cov), ('ftA-covered', ftA_cov),
                  ('ftA fit', fit_cov), ('ftA test', test_cov),
                  ('all-1016', [m['mid'] for m in bench])):
    v, n = mrr(pop)
    print(f'{name:15s} MRR@25 {v:.5f}  n={n}')
