NO-GO

## Defaults rejected

1. **Raise both caps because the combined 15→30 probe gained one public flip.** Rejected: `wcap` does not identify the contributing slice, and one flip does not show that either pool exceeds 30.
2. **Choose unlimited to avoid another cap decision.** Rejected: every estimate saturates below 80; only the weakest-margin tail distinguishes 80/unlimited from 50, and no leak-free outcome exists there.
3. **Treat cap arithmetic as a fire count or credit higher caps with the non-weak core's +2.0 units.** Rejected: 75 is only `15+30+30` capacity; the positive non-weak fires all occur before cap 15, while the decision here concerns only additions after 30.

## Leak-free price: cap 30 is already unlimited on r5

Universe is the 116 r5-clean hold lists, using the established independent-sanpier proxy. Units are summed MRR@25 changes; fix/hurt counts are rank-1↔2 outcomes. Each increment has its own 2,000-draw control, sampling the same slice and preserving fire count and rank-2 move mix. The v69 rows below are used for reach only, never for outcome prices, because the final V checkpoints trained on them.

| arm-b slice | full eligible / region | cap-15 total | cap-30 total | 30→50 increment | 30→80 increment | 30→unlimited increment |
|---|---:|---|---|---|---|---|
| non-weak | **7 / 24** | 7 fires, 4/0, **+2.00** | identical | 0 fires, **0.00** | 0 fires, **0.00** | 0 fires, **0.00** |
| weak | **17 / 81** | 15 fires, 0/0, **0.00** | 17 fires, 0/1, **−0.50** | 0 fires, **0.00** | 0 fires, **0.00** | 0 fires, **0.00** |

Every 30→50/80/unlimited increment has fit/test halves `0.00/0.00`, jitter p95 `0.00`, and `P(jitter ≥ observed)=1.00`. These are degenerate zero-fire controls, not evidence that hidden additions are safe; crucially, **none beats its control**. The +2.00 non-weak total is inherited from its seven top-ranked fires (`+1.50/+0.50`, jitter p95 +1.50), not a price for opening the cap.

The already-run weak 15→30 band is measurable and negative on this proxy: two added fires, one neutral and one break, **−0.50 units**, halves `0.00/−0.50`, jitter p95 `0.00`. The break is eligible position 16 (`AIKCUENREJQMNO`, truth at rank 1). The non-weak 15→30 band has zero r5 reach. Thus no cap above 30 has a positive leak-free incremental price.

## How many eligible lists could the 400 contain?

For comparability with T12, first apply each covered-region eligible rate directly to the working 130 non-weak / 270 weak split:

| reach-only source | non-weak rate → estimate | weak rate → estimate | combined estimate |
|---|---:|---:|---:|
| r5 clean | 7/24 = 29.2% → **37.9** | **17/81** = 21.0% → **56.7** | **94.6** |
| v69/web1208 | 11/60 = 18.3% → **23.8** | 7/66 = 10.6% → **28.6** | **52.5** |

The resulting expected additions over cap 30 are:

| slice | source | 30→50 | 30→80 | 30→unlimited |
|---|---|---:|---:|---:|
| non-weak | r5 / v69 | **+7.9 / 0** | **+7.9 / 0** | **+7.9 / 0** |
| weak | r5 / v69 | **+20.0 / 0** | **+26.7 / 0** | **+26.7 / 0** |

These are extrapolations, not observed hidden counts. Including coverage in the denominator lowers the non-weak estimates to **12.9–26.0** (versus 37.9 with r5's conditional rate) and gives weak estimates of **22.5–56.7**. The 130/270 split itself comes from the visible-400 weak-mask proxy; `data/test.parquet` is not the scored hidden set. r5 also lacks the production library guard, post-STRAT lists, ExtLib/VT weak snapshots, and complete ICE/GL margin terms.

Two corrections to T12 matter here. Its weak rate used 15/81, the cap-15 **selected** count; the full eligible numerator is 17/81. And `wcap writes 75` was only a ceiling: there is no hidden fire audit. The board's 0.539→0.543 step establishes only that at least one slice had more than 15 eligible lists and at least one added public fire. It does **not** prove both caps bound, identify the slice, or show more than 30 eligible in either slice. The tied r2d/r2x probes changed non-weak votes as well as cap/order, so they make weak attribution plausible but do not prove it.

## One conditional diagnostic, not a score-positive arm

If one slot is deliberately spent on attribution, the next best single test is **weak-only cap 50**, already built as `kaggle/p531wc50w`; keep the non-weak cap at 30. In `p531wcap` cell index 41, selection line 273, change only the final weak slice:

```python
# non-weak stays [:30]
[x for x in fires['b'] if x.get('weak') is True
 and x['mid'] not in sets[C2_ARM]][:30]
# ->
[x for x in fires['b'] if x.get('weak') is True
 and x['mid'] not in sets[C2_ARM]][:50]
```

Do not change `C2_CAP`; arm-b writes are controlled by these two `sel` slices, while `C2_CAP` remains 15 for arm a/audit.

**Price:** 0 added r5 fires and 0.00 units at 50, 80, and unlimited; 2,000-draw increment control p95 = 0.00. Hidden reach at weak 50 is **0–20 added swaps** under the requested r5/v69 extrapolations. In the positive-reach r5 scenario, cap 50 obtains 20 of the 26.7 additions available from unlimited (**75%**); moving from 50 to 80 buys only 6.7 lower-margin swaps, and unlimited buys nothing beyond 80 in any estimate.

**Risk:** this is an unpriced board diagnostic, not an arm that cleared the required control. The immediately preceding weak band was −0.50 on r5, and later fires have smaller fused margins. Each extra rank-1↔2 swap is ±0.5 MRR on its molecule: one net public flip is ±0.004, and one net private flip is about ±0.00182. Twenty added hidden swaps would be about 6.25 public swaps under a random public/private split, so a coin-like marginal band can move the board by several quantization steps in either direction. The expected-score action is therefore to **remain at 30/30**; do not spend a slot on 80, unlimited, both-slice 50, or non-weak-only 50 before the weak-50 attribution result.

Reproduction: `analysis/deepseek/t13_caps.py`; raw cap totals, direct increments, eligible ledger, denominator audit, controls, and extrapolations: `analysis/deepseek/work/t13_caps.json`; extracted production cell: `analysis/deepseek/work/t13_caps_cell41.txt`.
