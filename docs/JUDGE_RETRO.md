# Which judge predicted the private score?

159 paired tests on our account: a test and its base, both scored. A flip = one molecule entering or leaving rank 1: 0.0080 public, 0.0036 private.

## 1. The public board as the judge

Correlation of public change vs private change over all pairs: **0.57**.

| Public move | Pairs | Private went the same way | Private went the other way | Private tie (< 1 flip) |
|---|---|---|---|---|
| < 2 flips (TIE band) | 139 | 19 | 19 | 101 |
| 2-3 flips (WEAK) | 5 | 3 | 1 | 1 |
| >= 3 flips (SIGNAL) | 15 | 10 | 2 | 3 |

Public ties at exactly 0.000: 46 pairs. Their private change ranged -0.013 to +0.009 (9 of them moved 1+ private flip).

## 2. Our offline benches as the judge

| Test | Offline said | Public change | Private change | Who was right on private |
|---|---|---|---|---|
| public 0.479 midx with stock | GO: ftA GLACIER: 3000-mol bench top-1 0.669->0.707, NP bench p=0.01 | -0.012 | +0.004 | offline |
| nn480 glA | GO: ftA GLACIER (same) | -0.013 | +0.000 | public |
| nn480 ctrl | GO: control scorer: bench_np top-1 0.206 vs 0.143 | -0.006 | +0.000 | public |
| p482 glA | GO: ftA GLACIER (same) | -0.009 | -0.003 | public |
| p492-frigid v3 | GO: FRIGID de novo: offline top-1 timsTOF 48% | -0.002 | +0.002 | public |
| p492-mist | GO: fine-tuned MIST: offline timsTOF +0.044 | -0.011 | +0.006 | offline |
| vt509-nist-graftu | GO: graft family: offline net +0.08 | +0.000 | +0.002 | public |
| vt509-nist-graft | GO: graft + consensus: offline net +0.08 | -0.004 | +0.004 | offline |
| vt509-nist-graftu3 | GO: graft family | +0.000 | -0.002 | public |
| vt509-nist-graftus | GO: graft family | +0.000 | +0.002 | public |
| vt509-nist-graftun graft uni | GO: graft family | +0.000 | +0.002 | public |
| p514-lam0585 [GPU] | GO: lam0585: leak-free bench GO | -0.005 | +0.007 | offline |
| p514-lam0510 [GPU] | GO: lam0510: leak-free bench GO | -0.005 | +0.006 | offline |
| p524pop [GPU] | NO-GO: popularity promotion: an_popiso NO-GO on the clean bench (board probe anyway) | -0.064 | -0.025 | both |
| p531pos [GPU] | GO: skip negative-only lists: subq bench GO | -0.004 | -0.002 | public |
| p531dp [GPU] | GO: deep PubChem rescoring: R8/R10 +0.04..0.10 | -0.013 | -0.011 | neither |
| p531dvt [GPU] | GO: deep rescoring on VT tier: R10 family | -0.013 | -0.017 | neither |
| p531r2w [GPU] | GO: rank-2 swap on weak lists: r13_fx anatomy + bench | +0.008 | +0.007 | offline |
| p531tnw [GPU] | GO: V11-TNP fine-tune: bench +0.022, CI90 +0.007..+0.038 | +0.000 | +0.000 | public |
| p531wcg [GPU] | GO: V10-ratio guard: r5 bench | -0.012 | +0.000 | public |
| p531wc50g [GPU] | GO: V10-ratio guard: r5 bench | -0.012 | +0.000 | public |
| p531wcg15 [GPU] | GO: V10-ratio guard: r5 bench | -0.012 | +0.000 | public |
| p531rb [GPU] | GO: ring-closure swap: t16_newd GO | +0.000 | +0.000 | public |
| p531rb2 [GPU] | GO: ring-closure swap v2: t16_newd GO | +0.000 | +0.000 | public |
| p531dpc [GPU] | GO: deep 4/4 challenger: t16_newa MAYBE | +0.000 | +0.000 | public |

On these 25 tests, the offline verdict matched the private direction 7 times; the public board (2-flip tie band) matched it 17 times. 'Matched' for a GO means private went up by 1+ flip; for a NO-GO it means private did not go up.

Mean private change of offline GO tests: **+0.0003** (n=24); mean public change of the same tests: -0.0052.

## 3. What this means

Re-run with `python analysis/retro/judge_retro.py`. Pairs, bases and offline verdicts are listed in the script.

1. **Inside the tie band, the public board is a coin flip.** 139 of 159 tests moved public by less than 2 flips.
   Where private moved, it went the public direction 19 times and the other way 19 times. The "< 2 flips = TIE"
   rule is right.
2. **Big public moves were mostly real.** Moves of 3+ flips had the right private direction 10 times out of 12.
   For paired tests (one change from a base), public and private correlate at 0.57. That is much better than the
   0.20 across unrelated submissions. So the board was fine for big, paired changes.
3. **Our offline benches were optimistic, not wise.** The 24 tests that a bench called GO averaged +0.0003 on
   private (public -0.005). The bench was right against the board in 6 clear cases (ftA, MIST fine-tune, graft,
   both lam tests, r2w), but most GOs were zero on private.
4. **The real problem was effect size.** Almost everything we tested was too small for any judge to see.
   Neither the board nor the benches could tell a 0-2 flip change from noise. The fix is bigger changes
   (new trained models, new data), not a better referee for tiny ones.
5. One costly exception was not small: switching from our own line to the copied p464 was +2 flips public
   (WEAK) and -5 flips private.
