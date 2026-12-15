# CASMI26 | LB 0.524 | Rerank only where it helps

**Public score 0.524.** Version 1 of this notebook made that submission. This version only adds text; the code cells are identical. You can copy it and submit it as it is: every input is public.

### TL;DR
- **Start:** the two public 0.521 notebooks merged into one: koushikrudra's [Overlay + GLI](https://www.kaggle.com/code/koushikrudra/lb-0-521-casmi-overlay-gli) (with the AN2 analog insert) plus the GLACIER input policy `AS355` from kozykappa's [Isomer Fusion AS355](https://www.kaggle.com/code/kozykappa/casmi26-lb-0-521-isomer-fusion-as355). The merge alone scores **0.521**.
- **Change:** three small cells, about 90 lines. For *weak* molecules (no close library spectrum, positive mode only), the answer list is taken from a copy saved **before** the last three rerankers ran. Every other molecule keeps its final list.
- **Result:** 0.521 → **0.524**. No training, no new data, no new model. The change only decides **where** three existing rerankers may act.

## The idea in one picture

```
 V66AG pipeline -> analog channel -> virtual NP tier -> VT x analog agreement
                                      |
                     [NEW 1] save a copy: submission_pre_overlay.csv
                                      |
 late rerankers:  formula-consensus overlay -> AN2 analog insert -> ICE+GL isomer fusion
                                      |
                                 final lists
                                      |
                     [NEW 2+3] STRAT: is the molecule weak?
                                yes -> its list from the saved copy
                                no  -> its final list (unchanged)
```

## Why this can work

The last three stages are **rerankers**. A reranker gains when the answer sits below rank 1 and gets lifted, and it loses when the answer is already at rank 1 and gets pushed down. Which effect wins depends on how good the reranker's evidence is **for that molecule**.

| stage | what it does | evidence it uses | can it change rank 1? |
|---|---|---|---|
| formula-consensus overlay | re-orders the top 25 | PubChem citations, LOTUS references, how often a formula recurs in the list, mass error | yes, from ranks 2-4 |
| AN2 (analog rank-2 insert) | puts the analog channel's best generated structure at rank 2 | analogs of library neighbours one biotransformation away | no, but ranks 2+ move down by one |
| ICE+GL isomer fusion | re-scores same-formula isomers in the top 25 | spectra simulated by ICEBERG and GLACIER | yes |

Each stage was kept because the score **on the whole board** went up or held, i.e. on average. Whether it helps in every kind of molecule was never checked.

The **weak group** is where the pipeline has the least to go on. A molecule is weak when all three hold:

1. no library spectrum matches it well (best library cosine `library_max` < 0.825),
2. the external-library stage left its rank 1 alone,
3. all of its spectra are positive mode.

These are the conditions of the 'restpos' stratum in ishankarnick's [virtual NP tier](https://www.kaggle.com/code/ishankarnick/casmi26-lb-0-512-parent-spectrum-evidence): the tier runs only outside this group, because inside it the tier scored 0.000 on the board. In the visible test file, 270 of 400 molecules are weak.

So the test was simple: **in the weak group, undo all three late rerankers at once, and leave everything else alone.**

## What the board said

Every row is one of my submissions on the same merged base (2026-12-03 and 12-04).

| arm | change | public |
|---|---|---:|
| the two 0.521 notebooks merged (= this notebook without the new cells) | none | 0.521 |
| fill ranks 2-9 of weak lists with well-documented natural products of the measured mass | inserts below rank 1 | 0.517 |
| fill free ranks of weak lists with documented NPs and generated analogs | inserts below rank 1 | 0.518 |
| restore the old leader when the analog channel also picks it (all molecules) | rank-1 restore | 0.521 |
| **weak group: list from before the overlay, AN2 and ICE+GL (this notebook)** | **undo three rerankers** | **0.524** |

The two losing arms were my first try at using the "free" lower ranks of weak lists. They lost 0.003-0.004, so those ranks are not free: correct answers do sit at ranks 2-4 of weak lists. Those are exactly the ranks the late rerankers shuffle, and that is what led to this arm.

The public 0.522 notebooks (jiyuhao1213's [v214](https://www.kaggle.com/code/jiyuhao1213/casmi26-v214)) point the same way from another side: they keep the ICE+GL fusion but forbid it to change rank 1.

## How much is +0.003?

The public board has about 125 molecules, and the metric is MRR. One answer moving from rank 2 to rank 1 is worth +0.004; from rank 3 to rank 2, +0.0013. So +0.003 is roughly one molecule moving up. It is a real public-board gain, but a small one, and the private board holds other molecules. For scale: a notebook whose code is identical to one of the 0.522 notebooks shows 0.521, so a 0.001 difference can come from rounding alone. I have not yet checked which of the three rerankers causes the gain, because this arm undoes all three at once.

## What you will see in the commit run

The commit run ranks the visible test file. There the late stages change no weak list, so the STRAT cell prints `"weak": 270, "changed": 0` for 400 molecules. That is expected. The commit run checks the code path (the copy exists, the group can be computed, every list is valid); the change itself acts in the scoring rerun on the hidden molecules. The commit takes about 40 minutes on a T4, the scoring run 6.5 to 8 hours.

## Knobs (the last two cells)

- `STRAT_ON = False` gives the merged 0.521 notebook back.
- `STRAT_GROUP = 'nonweak'` is the mirror test: undo the late rerankers everywhere **except** the weak group.
- `STRAT_SNAPSHOT` picks the saved copy to restore. `'submission_pre_overlay.csv'` (default) undoes all three stages, while `'submission_pre_icegl2.csv'` undoes only the isomer fusion.
- `lib_tau` in `_weak_group()` (default 0.825) sets where "weak" begins.

**Safety.** The STRAT cell runs last and only swaps whole lists between two files the pipeline wrote. It checks that row order is unchanged and every list has 1 to 25 entries. If it fails in the scoring rerun, `submission.csv` is kept as it is (the 0.521 lists). In a commit run a failure raises, so a broken cell cannot be submitted unnoticed.

## Credit

This is koushikrudra's [LB 0.521++ CASMI+ Overlay + GLI](https://www.kaggle.com/code/koushikrudra/lb-0-521-casmi-overlay-gli) with one setting from kozykappa's [LB 0.521 Isomer Fusion AS355](https://www.kaggle.com/code/kozykappa/casmi26-lb-0-521-isomer-fusion-as355) and three new cells. Those notebooks stand on José Pedro Solano's [V66AG](https://www.kaggle.com/code/josepedrosolano/casmi26-v66ag) and its analog channel, dennis6886's public reproduction, the formula-consensus overlay of [exp375](https://www.kaggle.com/code/shalukumari456/casmi26-exp375-parent512-0516-h1n1), adityaraj0612's [ICE+GL fusion](https://www.kaggle.com/code/adityaraj0612/casmi26-exp355-0511-icegl-only) with ahmedberatozer's ICEBERG and GLACIER datasets, and ishankarnick's virtual NP tier, whose 'restpos' stratum is the weak group used here. The credits in the cells below stand as written, and every dataset author is listed in the Data tab. The code is Apache 2.0, like its parents.

If this saved you a submission, an upvote helps others find it. Please upvote the notebooks it builds on as well.

---
*Below: koushikrudra's original notebook header, unchanged.*
