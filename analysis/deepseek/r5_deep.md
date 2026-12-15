GO

# R5-deep — four e160 scorers on a deep same-formula pool

## Defaults rejected
1. Reusing `big_depth`'s 100 class-3 timsTOF truths: the pool and the 5-slot channel were built around them, so a lift there is a fit, not a test.
2. A raw `inchikey14` leak filter: it passes all 200, but 39 collide with a `train.parquet` row on the tautomer-canonical `score_key`. Both sides are matched on it; the 34 scored ones are dropped.
3. Judging top-25 against `big_depth`'s 10 % without depth-matched controls: at depth 300 chance is 8.3 % conditional; the 10 % was at 14k, where chance is 0.18 %.

## Setup
200 external GNPS/MassBank molecules (232 spectra) → 161 leak-clean (99 LC-QTOF, 59 LC-QFT; 113 [M+H]+, 16 [M-H]-), 151 analysed. Pools: exact RDKit formula from the PubChem ±10 ppm tier ∪ 710k casmi26 pool ∪ COCONUT, deduped on `score_key`, cap 2000. Median pool 639; truth in full pool 86 % (138/161), first 300 78/151. Shipped checkpoints, CPU, fixed z-fusion 0.48/0.22/0.16/0.14.

## Result
151 queries at depth 300; GO set: 97 with pool ≥300 (31 truth-in), top5 64.5, top60 90.3.

| arm | top1 | top25 | top25 all | MRR@25 all | median |
|---|---|---|---|---|---|
| fused | 32.3 | **87.1** [74.2, 97.1] | 27.8 | 0.153 | 3 |
| crossphys | 32.3 | 90.3 | 28.9 | 0.150 | 3 |
| V10 | 25.8 | 83.9 [69.4, 96.3] | 26.8 | 0.126 | 4 |
| V9 | 29.0 | 77.4 | 24.7 | 0.133 | 4 |
| V11 | 22.6 | 67.7 | 21.6 | 0.111 | 6 |
| sanpier | 3.2 | 25.8 [11.8, 41.7] | 8.2 | 0.018 | 40 |

Depth 100: fused top25 94.5 [88.2, 100], MRR 0.214; all 151 at 300: 91.0 [84.3, 97.1], MRR 0.278, top5 70.5, top60 94.9. Depth 1000 (24 queries, 12 present): fused top25 58.3 [30.0, 87.5], MRR 0.069, median 17; crossphys alone 75.0.

## Controls
Chance at 300: 8.3 % conditional, 2.7 % unconditional. Shuffled fused: top25 2.4 %, MRR 0.0034. Prior+noise jitter (100 draws, fit-selected λ): MRR 0.0010; six arms clear it 17–150×. Per-arm noise: fused 0.197/0.196, sanpier 0.030/0.019; V9 loses (0.179/0.185).

## Board price
Keep the leader, insert top-k fused at 2..k+1, push the shipped 25 down (0.612 present / 0.388 absent, SIM histogram). Depth 300, k=22: measured rescue ρ=0.87 → +0.107 gain, −0.041 displacement, net **+0.067**; break-even ρ=0.32. At `big_depth`'s class-3 ρ=0.10: **−0.028**. Depth 100/1000: +0.087/−0.027, −0.001/−0.034.

Runtime 4.4 candidates/s (16 threads, 228 s/1000): 400 molecules, D=100 2.5 h, D=300 7.6 h, D=1000 25.3 h; only D≤300 fits 9 h.

## Verdict
Bar met: 87.1 % [74.2, 97.1] vs 10 %. But `big_depth`'s 10 % was 56× chance, ours 10.5×: the raw comparison flatters a 300-deep pool. The scorer is real; board transfer bets on the absent bucket, positive only at ≥32 % rescue — the one class-3 number (10 %, old scorer) says no. GO for the scorer; no k=22 insert without a class-3 test.
