# Validation that you can trust, and how to price an idea on it

## Build it in week 1, not week 6

- Same domain as the hidden set (instrument, source, class mix). In CASMI26 the trustworthy source was a public
  model's documented 10% identity holdout (18k timsTOF molecules); every earlier "panel" or simulation leaked or
  was too easy and did not track anything.
- Leak audit of every trained component you use (public checkpoints memorize their training molecules: one
  scorer's top-1 was 0.585 on seen vs 0.171 on unseen molecules). Hide the validation identities from every
  library and candidate pool the pipeline searches.
- Run the FULL pipeline on it, including candidate generation, so absent truths are absent there too. A bench
  where the truth is always in the list prices rescue ideas far too high (deep rescoring: bench +0.04..+0.10,
  board -0.013).
- Two splits if you can (an unseen-group split and a coverage split), averaged.
- Seal half: tune on one half, look at the other once per idea family.
- Check its noise: run the same config with two seeds / two halves; the difference is your noise floor.
- Check that it orders 3-5 past submissions like the PRIVATE board would - when private scores are not yet
  known, at least check it is not contradicted by large (5+ flip) public moves.

## Price every idea the same way

`scripts/price_idea.py` on a CSV of (item, base_rank, new_rank):
- delta and fixes/hurts (count the hurts on items the base already gets right - that is the floor);
- a same-size random-change control (beats random?);
- split halves (both halves non-negative?);
- bootstrap CI.

Keep an idea ledger: every priced idea, its numbers, its verdict, so the count of tries is visible. With 50
ideas priced on one bench, 2-3 will pass p<0.05 by luck. A sealed-half confirmation is what separates them.
Bench order matters: in CASMI26 the same rule priced +1.48 on one base ordering and 0.00 on another; price on
the ordering the real pipeline produces.

## Skeptic pass before a submission (adapted from the CASMI26 board-skeptic agent)

1. Is the bench population like the hidden set? Truth always present = optimistic.
2. Train leaks for every model involved?
3. Loss side: price with rescue = 0. How many present truths are pushed down?
4. Was any threshold chosen on the same data it is scored on? Is there a control it beats?
Answer: floor delta, realistic delta, TEST / DO NOT TEST, and the cheapest probe that settles the doubt.
