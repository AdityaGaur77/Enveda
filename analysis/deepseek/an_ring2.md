NO-GO

## Defaults rejected

1. **Flip `max_breaks=2` in `frag_rescore`.** It is the switch already in the vendor module. Rejected because it cuts every bond pair, C(nb,2), and returns masses without atom masks, so the path term would be lost and a ring opening could not be told from two substituent losses.
2. **Turn ring evidence into a ring-size prior, or retune the fusion weight on the judge.** Rejected: that is the rank-1 prior class `an_iso75` already killed, and a weight fitted on the evaluated 234 is not the frozen test.
3. **Use RDKit BRICS/RECAP.** Rejected: it cuts retrosynthetic functional-group bonds only and cannot open a ring at an arbitrary bond pair, so its pieces would miss CE products.

## What was run

`analysis/deepseek/ring2/ce_fps_ring2.py` copies the codex3 discriminator. Fragments are intact + every one-bond cut + two-bond cuts where both bonds share an SSSR ring, or one ring bond plus one exocyclic bond. H shifts −2…+3, 0.005 Da, 45 peaks and the 0.35 coverage / 0.65 path score are unchanged. Cap is 4096 fragments per candidate: max observed 577 (p90 165, mean 94), 0 of 5,733 candidate SMILES capped. The cap is a guard; ring selectivity is the real bound.

The judge harness `ring2_eval.py` copies `codex4_eval.py`: 5,826 candidates, 234 molecules, 107 fit / 127 test.

## Result

The fit half selects w = −0.05 (fit MRR 0.5958 → 0.5966). Test MRR@25 is 0.6406 versus base 0.6423; ΔMRR = −0.0017, bootstrap 95% CI [−0.0047, +0.0001], 0 rank-1 wins and 0 losses. The CI straddles zero, so the GO rule fails. Coverage-only (w = +0.15) gives ΔMRR −0.0062 [−0.0209, +0.0076]; path-only selects w = 0. Standalone MRR@25 is 0.196 versus 0.201 for one-bond CE-FPS.

## The 22 ring-system (T2) molecules

All 22 have judge spectra; 10 fit, 12 test. The ring cuts do reach them. Mean coverage rises from 0.230/0.214 (truth / rank-1 impostor) to 0.414/0.354, and the truth-minus-impostor gap flips from −0.027 to +0.022: 12 of 22 improve and 12 turn positive (4 before). Twelve truths climb in raw score rank, nine fall, one is unchanged; five move from 13–25 into the top 8 (`s4f9d1` 22→7, `sd038c` 19.5→4, `s4f3d1` 19→6, `s602c6` 16.5→5.5, `s13bde` 13.5→3.5). The losses hit the top (`s7a9d3` 1→2, `se6a70` 4.5→14), so T2 standalone MRR falls, 0.194 → 0.152, and the frozen test-side fused delta is 0.000 [0.000, 0.000].

## Runtime

267 s wall for 234 molecules on four workers: 2.25 CPU s/molecule scoring (median 2.16, p90 4.01) plus 0.55 s/molecule enumeration, 2.80 s/molecule total. Inside the Kaggle hour.

## Verdict

Cutting one bond is a real blind spot for ring-system isomers: the second ring bond turns their coverage evidence from anti-truth to pro-truth. It is not the binding constraint on this judge: the frozen weight goes slightly negative and the test CI contains zero. CE-FPS does not fail only because it cuts one bond.

No edits to `kaggle/` or `HANDOFF.md`; no pushes or submits.
