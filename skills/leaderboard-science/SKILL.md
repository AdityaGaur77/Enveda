---
name: leaderboard-science
description: Read a Kaggle-style public leaderboard without fooling yourself, design board probes, judge public notebooks, and choose final submissions. Use before trusting a public score difference, before copying a top public notebook as a new base, when the board disagrees with offline validation, and when picking the final 2 submissions.
---

# leaderboard-science

## The lesson this skill exists for

CASMI26 (Kaggle, MRR@25, 400 hidden molecules, ~125 public): over two months our best public score went
0.419 -> 0.543 (rank 99 of 7,425 on the public board). The private score of those same submissions went 0.357 ->
0.373. Our best private score, 0.379, came on day 13, from our own fine-tuned model, and we abandoned that line
because a copied public notebook scored higher on the public board. Across 206 submissions above 0.40 public,
public and private correlated at 0.20. Treating "the board is the only judge" as doctrine cost the most.

## Before you read any public number

Run `python scripts/lb_noise.py --n-public <n> --n-total <N> --subs <count> --k <items your change touches>`.
It gives the size of one flip, the noise of one public score, how far public and private of one submission
may differ by chance, and the winner's-curse bound on your best public score. Write the flip size down; every
later decision is in flips, not in decimals.

Log every board result with `python scripts/board_log.py add --log board_log.csv --name <new> --base <base>
--public <x> --base-public <y> --n-public <n>`. It labels the move TIE (< 2 flips), WEAK (2-3) or SIGNAL (3+).
A TIE is never a win or a loss. In CASMI26, 11 of our submissions tied at 0.543 public; their private scores
ranged 0.364 to 0.379. Checked after the comp on 159 paired tests: under 2 flips, private went the public way
19 times and the other way 19 times (a coin flip); at 3+ flips it went the public way 10 of 12 times, and paired
public-private correlation was 0.57. So big paired moves on the board are real; small ones are noise.

## Rules

1. **A difference under 2-3 flips is not evidence**, unless it is paired (same pipeline, one change) and you
   know which items changed. A public tie often means "no public item changed", not "no effect".
2. **The public board is one small sample of the hidden set, selected on by every team.** Public notebooks that
   top it are the winners of thousands of selections on those same items. Copying them moves the public score
   much more than the private one (CASMI26 copy chain p464 -> p531s: +0.061 public, +0.006 private). Use them for code and
   components; do not treat their public score as their quality.
3. **When local validation and the board disagree, check the board's noise before blaming validation.** In
   CASMI26 we concluded "offline gains never transfer" from public moves of 1-2 flips. The private scores later
   showed several public "losses" were private ties (fine-tuned GLACIER swap: -0.012 public, 0.000 private) and
   the switch to a copied public base was a private loss (+0.017 public, -0.018 private).
4. **Build validation that mirrors the hidden set** (same instrument/domain, held-out identities, leak audit of
   every trained component), with a sealed half you look at once. Tune on it, not on the board. The 2026
   BirdCLEF winner tuned post-processing on two domain-shaped validation splits and found those settings beat
   ones re-tuned on the board.
   If the hidden mix of cases is unknown, give each case class equal weight and fix the weights before you
   choose any model (CASMI26 4th place). Build hard classes by removing information (delete the reference
   spectrum, delete the DB entry), not by filtering to the cases your change can fix.
   A dose test beats a board score: CASMI26 3rd place raised one component 0% -> 30% -> 50% -> 100%; local CV
   rose each step, private rose each step (0.472 -> 0.479), and public fell each step (0.560 -> 0.549).
5. **Use the board for what it is good at:** catching broken runs (big drops), checking that a feature runs at
   all, and confirming large effects.
6. **A tail change (ranks 2-25 under MRR, calibration, ordering below the top) moves the public board less
   than one flip per item and is usually invisible there, but it is real on the private part.** In CASMI26 the
   only December submission at the private best (0.379) was a tail-ordering change that tied on public.
7. **Count your selections.** After N submissions the best public one is optimistic; the bound is in the script
   output. Pre-register what a probe must show before you see its score.

## Designing a probe

- One change from a base with a known score. Estimate k = hidden items it alters, then expected public hits =
  k * n_public / n_total. If that is under ~3, the probe cannot answer the question; run it only to check it does
  not break anything, or make the change bigger.
- Write the question and the decision rule in the log before the score arrives.
- Stacks of several changes need each part to be priced on validation first; a stack that ties tells you little.

## Final selection (usually 2 picks, best private counts)

1. Pick A = the submission with the strongest evidence that does not come from the public board (validation,
   held-out data, the mechanism). Its public score only needs to be "not broken".
2. Pick B = different in kind from A: a different model family, or a different change that is also validated. Two
   near-clones hedge nothing. Include a tail-ordering improvement if you have one validated.
3. Never pick two variants that differ only in knobs tuned on public ties. Measure it: count how often the two
   picks put the same item at rank 1 on validation. Over ~90% = one bet twice. CASMI26 6th place picked two runs
   at 98.1% agreement and left out a 72.8% run that scored +0.028 private. Ask: which competitive run is right
   where pick A fails?
4. Check the board's shape (ties, medal lines, tie-break rules). If thousands of teams sit on one copied score,
   a variant that beats the copy on private by any amount jumps the whole block, and an exact copy is worth no medal.
5. Check prize rules before the pick: if winners must ship training code for every artifact, a pick built on
   public parts with no training code can lose the prize. CASMI26 2nd place dropped its best public run (0.569)
   for this; it scored 0.427 private, their pick 0.486.
6. Before the deadline: selections do not use submission slots; if none are selected Kaggle picks the best public
   ones. A run still scoring at the deadline may finish but cannot be relied on for selection.

## Signs you are overfitting the board

- More than half of recent submissions are one-knob variants of the top public notebook.
- You explain board moves of 1-2 flips with mechanisms.
- Your local validation keeps "losing" to the board and you stopped using it.
- Your public rank rises while your validation score is flat.
