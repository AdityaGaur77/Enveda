"""What score would the LB show under each hypothesis?

LB = 0.509 exactly, and every tail-only change we ever submitted returned exactly 0.509.
The bench's fused ranker has recall@25 = 0.959, top1 = 0.533, MRR@25 = 0.663.
If the hidden test had that rank distribution, MRR would be 0.663, not 0.509.

Solve: given MRR = 0.509 and rank1 = t, what tail mass can exist?
MRR = t + sum_{r=2..25} f_r / r  and  recall25 = t + sum f_r.
"""
import io, sys
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

H25 = sum(1.0 / k for k in range(1, 26))
SHUF = H25 / 25.0          # E[1/rank] of the truth for a uniformly shuffled 25-list
print(f'H25 = {H25:.5f}   shuffle multiplier = {SHUF:.5f}')

print('\nUniform-tail model: truth at rank 1 with prob t, else uniformly over 2..25 with prob g, else absent')
print(f'{"t":>6} {"g":>6} {"MRR@25":>8} {"recall25":>9} {"MRR|found":>10}')
for t in (0.50, 0.51):
    for g in (0.00, 0.02, 0.05, 0.10, 0.15, 0.45):
        tail = g * np.mean([1.0 / r for r in range(2, 26)])
        print(f'{t:6.2f} {g:6.2f} {t + tail:8.3f} {t + g:9.3f} {(t + tail) / (t + g) if t + g else 0:10.3f}')

print('\nBench reality (rr8_fused_ens, 2,932 molecules):')
print(f'  recall25 0.959   top1 0.533   MRR 0.663   -> tail mass g = 0.426, MRR|found = 0.691')
print('\nSo if the LB ran on a bench-like population the score would be ~0.66, not 0.509.')
print('=> the hidden test is NOT bench-like: its tail mass g is ~0-3 %, i.e. when the truth is')
print('   in the 25 it is almost always first, and otherwise it is not there at all.')
print('\nPredicted shuffle-probe scores:')
for name, recall in (('coverage-limited (g~0.02)', 0.53), ('bench-like (g~0.43)', 0.96)):
    print(f'  {name:28} recall25={recall:.2f} -> shuffled LB = {recall * SHUF:.3f}')
