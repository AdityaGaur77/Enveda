NO-GO

## Defaults rejected

1. **Promote the deep candidate favoured by V10/V9/CP/V11, or by their agreement.** That is the generic deep-rescue move, but here none of the four scored rank-26+ truths is in any neural signal's full-pool top 25, none is the best outsider, and the incumbent score already consumes all four models. The earlier deep-outsider board probes (`dp`, `dvt`) also lost 0.013.
2. **Append the most popular deep candidate as a new tail prior.** This is the obvious response to the oracle below, but popularity already has weight 0.25 in the base proxy, and prior tail/popularity experiments kept rediscovering the same non-transferring gain. I nevertheless priced a *single-slot* popularity replacement because it is the only signal that ranks any of these truths highly; its fit-only rescue did not survive the held-half/control gate.
3. **Use formula consensus to choose a deep isomer.** Formula consensus is constant on all four target lists, so it supplies no within-list discrimination. A wholesale deep insertion is not a way around that problem; it would merely repeat the already-losing deep-outsider family.

The project-specific choice was therefore not another full rerank: replace exactly one destination (rank 10 or rank 25), leave every other incumbent untouched, and require fit-selected random-score and same-size controls. That tests the small pool-rescue question without disturbing ranks 1-5.

## Answer: 4 scored rank-26+ misses; 45 pool misses in the broader sense

Bench: the required r5-clean **116 lists**, `r5_clean150.parquet` restricted to `research/r1213/ft/hold_keys.txt`, using the `n1_leakfree.py` order: pool-z V10/V9/CP/V11 with weights .48/.22/.16/.14 plus .25·z(popularity), then top 25. Base MRR@25 = **0.32656047**. MD5 halves have 56 fit and 60 test lists.

| bookkeeping category | lists |
|---|---:|
| truth absent from the final-list proxy top 25 | 58 |
| **truth present in the scored candidate ranking at base rank 26+** | **4** |
| truth anywhere in the underlying candidate pool but absent from top 25 | 45 |
| of those 45: present in the pool but absent from the 300/1000-row score cache | 41 |
| truth absent from top 25 and not in the underlying pool | 13 |

Thus the answer to the requested **rank-26+** question is **4 lists**, at base ranks **37, 96, 100 and 639**. The broader pool-membership count is **45**, but 41 of those have no six-signal score vector or computable base rank in this framework; they must not be silently labelled rank 26+ rescues. There are no duplicate scored keys.

## Which signal points at those four truths?

Ranks below are stable ranks **among outsiders only** (base rank 26+); the full-pool popularity rank is in parentheses. “Best neural” is the minimum among V10, V9, CP and V11. Formula-consensus z is zero for every candidate on all four lists, so its apparent ranks merely inherit base order and are not evidence.

| list | half | base truth rank | best neural outsider rank | popularity outsider (full) rank | formula consensus | reading |
|---|---|---:|---|---:|---|---|
| `GBVCHRDRVDOMQV` | test | 100 | V11: 247 | **5 (6)** | constant | popularity only in an oracle sense; no selected rule rescued it |
| `GEKLDGQKEZAPFZ` | fit | 37 | CP: 33 | **7 (11)** | constant | **popularity; actually rescued to rank 25** |
| `PSIRYXWQEOZQRA` | test | 96 | CP: 31 | **6 (6)** | constant | popularity only in an oracle sense; no selected rule rescued it |
| `WNSQVCFMXIBBOQ` | test | 639 | CP: 65 | 526 (544) | constant | **none of the six**; CP is closest but still far outside |

Across the four targets:

| signal | targets in signal's full top 25 | targets in outsider top 10 | targets that are best outsider | median outsider rank |
|---|---:|---:|---:|---:|
| V10 | 0 | 0 | 0 | 265 |
| V9 | 0 | 0 | 0 | 198 |
| CP | 0 | 0 | 0 | 49 |
| V11 | 0 | 0 | 0 | 211 |
| **popularity** | **3** | **3** | 0 | **6.5** |
| formula consensus | 0 | 0 | 0 | 73 (all tied) |

So **popularity is the only useful oracle signal, for 3 of 4 lists; the fourth has no qualifying signal**. This is not a claim that a deployable popularity rule recovers all three: no truth is the highest-signal outsider, and the real fit-selected rule recovered only `GEKLDGQKEZAPFZ`.

## Real-code price and jitter controls

The priced implementation is `analysis/deepseek/work/t15_pool_cell.py`, executed by `analysis/deepseek/t15_pool.py`; it is not a mathematical oracle. For zero-based base position `j`, it chooses the best outsider through base rank 100 by

```text
-log1p(j) + lambda * pool_z(signal[j])
```

and replaces the destination only if that score beats the destination incumbent by >1e-12. It preserves list length, uniqueness, ranks 1-5 and every non-destination incumbent. The grid is six signals × lambda {0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2} × destination {10, 25}. Selection uses the fit half only, then reports the untouched test half.

| fit-selected arm | fires (parity checked) | rescued / hurt | mean ΔMRR@25, all 116 | fit / test summed RR units | 2000-draw same-size control | 200-draw fit-selected random-score control |
|---|---:|---:|---:|---:|---|---|
| rank 10: V10, lambda .05 | 0 / 0 | 0 / 0 | **0** | 0 / 0 | mean 0, p95 0 | fit mean +.0130, test mean 0, full p95 +.1000 |
| rank 25: popularity, lambda .2 | 78 / 78 | 1 / 0 | **+0.00034483** | **+.04 / 0** | mean +.00154 units, p95 0, p_ge .03898 | fit mean +.00840, test mean 0, full p95 **+.04000** |

For the rank-25 arm, the estimand is the paired mean per-list ΔMRR@25 over the same 116 lists. The nominal gain is +0.04 summed RR units = **+0.00034483 MRR**, with a two-sided 95% per-list t interval of approximately **[-0.00034, +0.00103]**. It comes entirely from `GEKLDGQKEZAPFZ`, source rank 37 → destination 25. The other five signals' fit-selected prices are zero at both destinations.

**Neither arm qualifies.** The rank-10 arm is a no-op. The popularity arm has zero held-test gain and only ties the random-score control's full 95th percentile rather than beating it. Although it does beat the same-size control's full-set mean and p95, that full-set result does not override the frozen-half and random-score failures.

The zero-hurt count is not safety evidence: this bench has no truth at base rank 25, so replacing that slot cannot demote a truth. On another set, each displaced rank-25 truth costs 0.04 RR. The arm also changes 78 lists to obtain one fit-half rescue. Finally, cell 41 would need explicit full-pool order and pool-z signal exports through rank 100; wiring those exports would be a new integration requiring another parity run, not a justified patch from this result.

## Decision and reproduction

**Proposed notebook changes: 0.** Do not add either rule to `kaggle/p531wcap`. The only positive result is one fit-half list, worth at most 0.04 RR there, with no test-half transfer and no margin over the required jitter control.

Reused artifacts: `analysis/deepseek/work/t15_pool_Q.pkl` (cached 116-list data), `analysis/deepseek/work/t15_pool_cell.py` (real replacement wrapper), and `analysis/deepseek/work/t15_pool.json` (full 84-arm grid, targets, per-fire ledger and controls). Reproduction from the repository root:

```bash
python analysis/deepseek/t15_pool.py
```

The cached rerun reproduced all counts, selections, 78 parity-checked fires and control values. Seeds are 1513-based as recorded in the script/JSON; random-score controls use 200 draws and same-size controls use 2000 draws.
