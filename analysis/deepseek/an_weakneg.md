AGAINST

# AN_WEAKNEG — the weak-group rule in negative mode

## Defaults rejected

1. Bucket by mode, t-test mean MRR. The rule is about where the recoverable mass sits, not the mean; a mode gap answers a different question.
2. Fit 0.825 vs 0.90 here. Both constants are board-given; tuning them on 234 molecules with zero absent truths is selection noise, and the notebook's third condition (extlib left rank 1 alone) has no offline analog.
3. Argue from an_neg.md alone. It explains a mechanism without measuring the bands.

## Instruments

Primary bench_npc (n=1016): rank from z(nn)+z(GLACIER ftA)+z(pop), missing GL → molecule min (MRR 0.6625 on the 655 GL-covered = the documented 0.663). bench_npc lacks `library_max` and mode columns (its `sim` is truth-derived, so unused); mode from `spectra[].mode`, and the AN_SWAP analog (max neural cosine) stands in for library_max — degenerate, 91% of molecules under 0.825. Secondary out_v69-fair{0,1,2} (n=234): shipped `sub_rank`, real `lib_max`, mode from `eng1_rows` `f_n_pos`/`f_n_neg`. Bootstrap 10k, rng(0).

| bench | cell | n | r1 | 2-5 | 6-25 | rank 2 | miss |
|---|---|---|---|---|---|---|---|
| primary | pos <.825 | 663 | .81 | .15 | .04 | .08 | .01 |
| primary | pos .825-.90 | 62 | .58 | .33 | .09 | .20 | .00 |
| primary | neg <.825 | 153 | .64 | .29 [.21,.38] | .08 | .17 | .02 |
| secondary | pos <.825 | 83 | .72 | .27 | .01 | .19 | .01 |
| secondary | pos .825-.90 | 8 | .81 | .19 | .00 | .08 | .00 |
| secondary | neg <.825 | 12 | .51 | .45 [.18,.87] | .04 | .34 | .08 |

Shares of MRR by band; miss = share with no truth in the top 25.

## Answer

No. The rule predicts ranks 2-25 hold ≈0; the negative cells with n≥12 put 28-45% of their MRR there, and the low-lib ones 17-34% at rank 2 alone. The positive 0.825-0.90 band is the least weak-looking primary cell (rank 2 alone .20). Both additions look like the non-weak side.

Mechanism agrees: an_neg.md has the analogue channel as the only working signal for negative-only molecules (median rank 4, MRR .41), and the snapshot STRAT restores predates the analog insert. Undoing it deletes the channel that works.

Limits: no bench has the external-library stage or the three late rerankers, and v69-fair has 0/234 absent truths (4/234 cut) against 38.8% on the board, so the absolute 0.001 is not reproducible offline. The verdict rests on within-bench contrasts, where the target cells are consistently the more dispersed ones.

Numbers: `analysis/deepseek/work/an_weakneg.json`.
