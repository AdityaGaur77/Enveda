"""Synthetic sanity test for price_arms: 4 fake molecules with known structure.
- mol A: blind, chal truth at rank 3, all 4 agree -> fire = W, dRR = 1 - 1/3
- mol B: blind, leader truth, all 4 agree -> fire = L, dRR = -0.5
- mol C: blind, neither truth, 3/4 agree -> fires only in 3of4 arm, dRR 0
- mol D: covered (has_gl), 4/4 + gl agrees -> covered arm fires
- mol E: covered, 4/4 but gl disagrees -> only covered_b/4of4-without-gl arms
Cap behavior: mol B has the biggest margin -> cap 1 fires only B; guard: mol F blind with lib_max 0.9 excluded by guard.
Jitter: perturbing raws near the gate must move the fire set (test with big sigma).
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import price_arms as PA  # noqa: E402
from measure_pairs import c2_z  # noqa: E402


def raw_matrix(n, leader_raw, chal_raws, filler=0.0):
    """list of 4 lists aligned to top25; leader at 0, challengers after."""
    out = []
    for si in range(4):
        col = [leader_raw[si]] + chal_raws[si] + [filler] * max(0, 5 - 1 - len(chal_raws[si]))
        out.append(col[:5])
    return out


mols = []
pairs = []

# mol A: blind; top25 = [L, x, C(truth), y, z]; C beats L on all 4 (raw 2.0 vs 1.0, z-diffs ~ 1.0)
smis_A = ['LA', 'xA', 'CA', 'yA', 'zA']
raws_A = raw_matrix(5, [1.0, 1.0, 1.0, 1.0], [[2.0], [2.0], [2.0], [2.0]])
Z = [c2_z(raws_A[si], [True] * len(raws_A[si])) for si in range(4)]
dzA = [(Z[si][2] - Z[si][0]) for si in range(4)]
mols.append(dict(mid='A', eligible=True, leader='LA', leader_truth=False, has_gl=False, lib_max=0.5,
                 half='fit', top25=json.dumps(smis_A), raws4=json.dumps(raws_A), gl_raw=json.dumps([None] * 5)))
pairs.append(dict(mid='A', smiles='CA', rank=3, n_agree=4, margin44=min(dzA), margin_k=min(dzA),
                  fused=0.3, fused44=0.3, gl_dz=np.nan, gl_agrees=False,
                  chal_is_truth=True, leader_is_truth=False))

# mol B: blind; leader is truth; chal beats L on all 4 with a bigger margin than A
smis_B = ['LB', 'CB', 'xB', 'yB', 'zB']
raws_B = raw_matrix(5, [1.0, 1.0, 1.0, 1.0], [[3.0], [3.0], [3.0], [3.0]])
Z = [c2_z(raws_B[si], [True] * len(raws_B[si])) for si in range(4)]
dzB = [(Z[si][1] - Z[si][0]) for si in range(4)]
mols.append(dict(mid='B', eligible=True, leader='LB', leader_truth=True, has_gl=False, lib_max=0.5,
                 half='test', top25=json.dumps(smis_B), raws4=json.dumps(raws_B), gl_raw=json.dumps([None] * 5)))
pairs.append(dict(mid='B', smiles='CB', rank=2, n_agree=4, margin44=min(dzB), margin_k=min(dzB),
                  fused=0.4, fused44=0.4, gl_dz=np.nan, gl_agrees=False,
                  chal_is_truth=False, leader_is_truth=True))

# mol C: blind; 3/4 agree (scorer 0 prefers leader); neither is truth
smis_C = ['LC', 'CC', 'xC', 'yC', 'zC']
raws_C = [[1.5, 1.0, 0.0, 0.0, 0.0], [1.0, 2.0, 0.0, 0.0, 0.0], [1.0, 2.0, 0.0, 0.0, 0.0], [1.0, 2.0, 0.0, 0.0, 0.0]]  # leader col0, chal col1
Z = [c2_z(raws_C[si], [True] * len(raws_C[si])) for si in range(4)]
dzC = [(Z[si][1] - Z[si][0]) for si in range(4)]
mols.append(dict(mid='C', eligible=True, leader='LC', leader_truth=False, has_gl=False, lib_max=0.5,
                 half='test', top25=json.dumps(smis_C), raws4=json.dumps(raws_C), gl_raw=json.dumps([None] * 5)))
pairs.append(dict(mid='C', smiles='CC', rank=2, n_agree=3, margin44=min(dzC), margin_k=min(dzC[1:]),
                  fused=0.1, fused44=np.nan, gl_dz=np.nan, gl_agrees=False,
                  chal_is_truth=False, leader_is_truth=False))

# mol D: covered; 4/4 agree; GL agrees
smis_D = ['LD', 'DD', 'xD', 'yD', 'zD']
raws_D = raw_matrix(5, [1.0, 1.0, 1.0, 1.0], [[2.0], [2.0], [2.0], [2.0]])
gl_D = [0.2, 0.9, 0.3, 0.3, 0.3]
Zg = c2_z(gl_D, [True] * 5)
mols.append(dict(mid='D', eligible=True, leader='LD', leader_truth=False, has_gl=True, lib_max=0.5,
                 half='test', top25=json.dumps(smis_D), raws4=json.dumps(raws_D), gl_raw=json.dumps(gl_D)))
pairs.append(dict(mid='D', smiles='DD', rank=2, n_agree=4, margin44=1.0, margin_k=1.0,
                  fused=0.5, fused44=0.5, gl_dz=float(Zg[1] - Zg[0]), gl_agrees=True,
                  chal_is_truth=False, leader_is_truth=False))

# mol E: covered; 4/4 agree; GL DISagrees
smis_E = ['LE', 'EE', 'xE', 'yE', 'zE']
raws_E = raw_matrix(5, [1.0, 1.0, 1.0, 1.0], [[2.0], [2.0], [2.0], [2.0]])
gl_E = [0.9, 0.2, 0.3, 0.3, 0.3]
Zg = c2_z(gl_E, [True] * 5)
mols.append(dict(mid='E', eligible=True, leader='LE', leader_truth=False, has_gl=True, lib_max=0.5,
                 half='fit', top25=json.dumps(smis_E), raws4=json.dumps(raws_E), gl_raw=json.dumps(gl_E)))
pairs.append(dict(mid='E', smiles='EE', rank=2, n_agree=4, margin44=1.0, margin_k=1.0,
                  fused=0.5, fused44=0.5, gl_dz=float(Zg[1] - Zg[0]), gl_agrees=False,
                  chal_is_truth=False, leader_is_truth=False))

# mol F: blind but lib_max 0.9 -> guard excludes
smis_F = ['LF', 'FF', 'xF', 'yF', 'zF']
raws_F = raw_matrix(5, [1.0, 1.0, 1.0, 1.0], [[2.0], [2.0], [2.0], [2.0]])
mols.append(dict(mid='F', eligible=True, leader='LF', leader_truth=False, has_gl=False, lib_max=0.9,
                 half='test', top25=json.dumps(smis_F), raws4=json.dumps(raws_F), gl_raw=json.dumps([None] * 5)))
pairs.append(dict(mid='F', smiles='FF', rank=2, n_agree=4, margin44=0.9, margin_k=0.9,
                  fused=0.2, fused44=0.2, gl_dz=np.nan, gl_agrees=False,
                  chal_is_truth=False, leader_is_truth=False))

mols = pd.DataFrame(mols)
pairs = pd.DataFrame(pairs)
uni = PA.build_universe(pairs, mols)

checks = []
fires = PA.fires_from_pairs(pairs, uni, ('blind', 4, None, True))
checks.append(('blind 4of4 allcap fires A,B (not C 3/4, not D/E covered, not F guard)', set(fires) == {'A', 'B'}))
fires = PA.fires_from_pairs(pairs, uni, ('blind', 4, 1, True))
checks.append(('cap1 fires only B (biggest margin)', set(fires) == {'B'}))
fires = PA.fires_from_pairs(pairs, uni, ('blind', 3, None, True))
checks.append(('3of4 adds C', set(fires) == {'A', 'B', 'C'}))
fires = PA.fires_from_pairs(pairs, uni, ('blind', 4, None, False))
checks.append(('guard off adds F', set(fires) == {'A', 'B', 'F'}))
fires = PA.fires_from_pairs(pairs, uni, ('covered5', 4, None, True))
checks.append(('covered5of5 fires D only (E gl disagrees)', set(fires) == {'D'}))
fires = PA.fires_from_pairs(pairs, uni, ('covered_b', 4, None, True))
checks.append(('covered_b fires D and E (fused>0)', set(fires) == {'D', 'E'}))
fires_all = PA.fires_from_pairs(pairs, uni, ('blind', 4, None, True))
e = PA.evaluate(fires_all, uni, 'test')
# A is fit; B is a test fire with dRR -0.5 -> dmrr = -0.5/1016
checks.append(('evaluate test dMRR', abs(e['dMRR'] - (-0.5 / PA.N_BENCH)) < 1e-12 and e['W'] == 0 and e['L'] == 1))

# jitter: a near-tie gate must flip under 2% jitter; a wide gate must not
rng = np.random.default_rng(1)
uni_tie = {k: dict(v) for k, v in uni.items()}
uni_tie['A'] = dict(uni['A'])
gap = 0.002  # raw gap; within-list std ~0.7 -> sigma ~0.014 >> gap -> flips often
raws_tie = [[1.0 + gap] + [0.0] * 4, [1.0 + gap] + [0.0] * 4, [1.0 + gap] + [0.0] * 4, [1.0 + gap] + [0.0] * 4]
uni_tie['A']['raws'] = raws_tie
flips = 0
for d in range(30):
    jp = PA.jitter_pairs(uni_tie, rng, jitter=True)
    ja = jp[jp.mid == 'A']
    if len(ja) and int(ja.iloc[0].n_agree) < 4:
        flips += 1
checks.append(('near-tie gate flips under 2% jitter (>=1 of 30 draws)', flips >= 1))
jp0 = PA.jitter_pairs(uni, rng, jitter=False)
ja0 = jp0[jp0.mid == 'A']
checks.append(('no-jitter rebuild reproduces n_agree=4 for A', len(ja0) and int(ja0.iloc[0].n_agree) == 4))

ok = True
for name, passed in checks:
    print(('PASS ' if passed else 'FAIL ') + name)
    ok &= bool(passed)
print('ALL OK' if ok else 'FAILURES PRESENT')
