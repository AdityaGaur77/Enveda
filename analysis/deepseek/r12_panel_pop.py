"""Cross-check the core 'absent bucket' number on the local NP panel.

big_presence §3 Test 2 / big_depth say the hidden truth sits at median
popularity rank ~2,690 inside its mass window (only 2 % inside the top 60),
which is why the deep PubChem channel is worth only +0.0048.

The upstream NP-panel benchmark says the opposite: on 250 labelled timsTOF
natural products the correct structure is better documented than 99.7 % of its
mass-window neighbours (median), and a popularity prior lifts PubChem-channel
MRR@25 from 0.510 to 0.951 (top-1 40 % -> 93 %).

Possible reconciliation: duplicate connectivity rows (the tier has 3.7 rows per
connectivity; the upstream README says "group by pc_ik14"), and NaN handling
in the popularity columns. This script measures both.
"""
import numpy as np
import pandas as pd

D = r'ext/dmitriigluzdov__casmi26-natural-product-panel-benchmark'
cand = pd.read_parquet(D + r'/pubchem_candidates.parquet')
panel = pd.read_parquet(D + r'/panel.parquet')
cand = cand[np.isfinite(cand.fpnet_score)].copy()
cand['pop'] = cand.log_substances.fillna(-1.0) + cand.log_pubmed.fillna(-1.0)
cand['z'] = cand.groupby('molecule', observed=True).fpnet_score.transform(
    lambda x: (x - x.mean()) / x.std())
cand['S'] = cand.z + 0.25 * cand['pop']

rows_rank, dist_rank, fp_rank, s_rank, s_top, win, ntruthrows = [], [], [], [], [], [], []
n_rows_per_mol, n_dist_per_mol = [], []

for m, g in cand.groupby('molecule', observed=True):
    win.append(len(g))
    t = g[g.is_truth]
    ntruthrows.append(len(t))
    if len(t) == 0:
        continue
    t = t.iloc[0]
    rows_rank.append(int((g['pop'] > t['pop']).sum()))
    gd = g.sort_values('pop', ascending=False).drop_duplicates('connectivity')
    dist_rank.append(int((gd['pop'] > t['pop']).sum()))
    fp_rank.append(int((g.z > t.z).sum()))
    s_rank.append(int((g.S > t.S).sum()))
    s_top.append(bool(t.S >= g.S.max() - 1e-9))
    n_rows_per_mol.append(len(g))
    n_dist_per_mol.append(len(gd))

rr = np.array(rows_rank)
dr = np.array(dist_rank)
fr = np.array(fp_rank)
sr = np.array(s_rank)
print('molecules with a truth row in the PubChem window: %d / %d' % (len(rr), cand.molecule.nunique()))
print('truth rows per molecule: median %.0f  max %d' % (np.median(ntruthrows), max(ntruthrows)))
print('window rows per molecule: median %.0f  mean %.0f  max %d' % (np.median(win), np.mean(win), max(win)))
print('distinct connectivities per molecule: median %.0f  mean %.0f' % (np.median(n_dist_per_mol), np.mean(n_dist_per_mol)))
print()
for name, v in (('popularity rank, ROWS (dup connectivities kept)', rr),
                ('popularity rank, DISTINCT connectivities', dr),
                ('fpnet z rank, rows', fr),
                ('S=z(fpnet)+0.25*pop rank, rows', sr)):
    print('  %-46s median=%7.0f mean=%8.0f p90=%8.0f  top1=%5.1f%%  top25=%5.1f%%  top60=%5.1f%%' % (
        name, np.median(v), v.mean(), np.percentile(v, 90),
        100 * (v == 0).mean(), 100 * (v < 25).mean(), 100 * (v <= 60).mean()))
print()
print('truth is the argmax of S in %d/%d = %.1f%% of molecules' % (
    sum(s_top), len(s_top), 100 * np.mean(s_top)))
print()
print('panel columns n_pubchem_window: median %.0f  n_pool_window median %.0f  in_coconut %d/%d' % (
    panel.n_pubchem_window.median(), panel.n_pool_window.median(),
    panel.in_coconut.sum(), len(panel)))
print('panel mass_error_ppm: median %.2f' % panel.mass_error_ppm.median())
