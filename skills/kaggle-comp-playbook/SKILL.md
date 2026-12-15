---
name: kaggle-comp-playbook
description: START HERE for any Kaggle or ML competition (new or running). Phase-by-phase plan from day 1 to the final pick, with hard gates that block the mistakes made in CASMI26 (trusting a small public board, copy-chaining public notebooks, dropping your own best model, tweak-only probes, blind final picks). Routes to leaderboard-science, ml-comp-research, kaggle-code-comp-ops and helper-agent-fleet. Use when the user starts a competition, asks "what next", wants new ideas, wants to copy a public notebook, or is choosing final submissions.
---

# kaggle-comp-playbook

The other 4 skills hold the tools. This one holds the order of work and the gates.
Read `MISTAKES.md` in this folder once per competition, and again before the final week.

| Need | Skill |
|---|---|
| What a board move means, probe design, final pick | `leaderboard-science` (`lb_noise.py`, `board_log.py`) |
| Validation, error anatomy, ideas, pricing | `ml-comp-research` (`price_idea.py`, CASMI casebook, BirdCLEF lessons) |
| Build, push, babysit, submit notebooks | `kaggle-code-comp-ops` (`probe.py`, `cpu_twin.py`, `babysit.sh`, `subs.py`) |
| Cheap helper agents | `helper-agent-fleet` (`fleet.sh`, task templates) |

## Day 1 (before any submission)

1. Read the rules: team size, accounts (ONE account per person, no private sharing), external data, compute limits,
   daily slots, number of final picks, the public/private split.
2. Run `lb_noise.py` with the public and total test size. Write the flip size and tie band at the top of the log.
   Decide how much to trust the board: big public set, same domain as private (BirdCLEF 2026: public and private
   agreed) -> the board can be the judge. Small set or a different domain (CASMI26: ~125 items) -> build your own judge.
3. Start the decision log: `board_log.py` CSV. Every board result goes in it with its verdict (TIE / WEAK / SIGNAL).
4. Write the log header: goal, deadline, slots per day, what "the judge" is (it is NOT the public board).

## Week 1: the judge and the first own model

- Read the top write-ups of last year's edition (or the closest past competition) and start from their released
  weights. In BirdCLEF 2026, 4 of the top 5 did this; it beat training from scratch.

5. Build a validation set shaped like the hidden test (domain, unseen identities, full pipeline). Seal half.
   Unknown class mix: weight classes equally, fixed up front. Make hard classes by removing information.
   Check it against 2-3 board results once. From then on it is the judge.
6. Get a working baseline (a public notebook is fine) AND start your own trained line: fine-tune or distill a strong
   (foundation) model on in-domain data, then self-train on the unlabeled test inputs. Keep this line alive to the end.
   Build an ensemble of members that make different errors; measure their correlation; keep weights simple.
7. Error anatomy on validation: which bucket holds the most lost score? Write the table in the log.

## Every week

8. Ideas come from the protocol in `ml-comp-research/references/idea-generation.md`: research sweep, error table,
   a weekly portfolio (model / data / pipeline). Ideas come from the biggest error bucket. At least 1 of every 5 slots tests an idea that could move the score by
   3+ flips. Price it first with `price_idea.py` against a random control.
9. A public notebook may be copied for its parts. Before it replaces your base: GATE B below.
10. Script any task done twice by hand. Ask "status" once with a script, not by reading logs.

## Final 2 weeks

11. Freeze the judge. No new benches unless the old one is shown broken.
12. Score every final candidate on the sealed half, including tail-only changes the board cannot see.
13. Final pick: GATE F.

## Gates (do not pass without the check)

- **GATE A, reading a board result:** run `board_log.py add`. Under 2 flips = TIE. Never write a TIE as a win or a
  loss, and never build a rule ("X never transfers") on TIEs.
- **GATE B, switching base to a public notebook:** the new base must beat your current base on the sealed
  validation, not only on public. Keep your own line running next to it either way.
- **GATE C, dropping your own line:** needs validation evidence, not a public move under 3 flips.
- **GATE D, overruling validation with the board:** only if the board moved 3+ flips AND the validation is shown to
  be biased for this kind of change. Write which.
- **GATE E, any written doctrine** ("the board is the only judge", "fine-tunes never transfer", "X is a NO-GO"): date it,
  list its evidence and the scale tried. Re-check it when the evidence changes.
- **GATE F, final pick:** pick A = strongest validation evidence; pick B = different in kind. Never 2 near-clones,
  never a plain copy of a public notebook. Use the sealed half to rank candidates that tie on public.
  Measure rank-1 agreement of A and B on validation (over ~90% = one bet). Check prize rules: training code for every artifact.
- **GATE H, before any idea gets a slot:** `idea_size.py`. Oracle under 3 public flips or expected under 2 after
  shrink = no slot.
- **GATE I, principle check:** every rule or prior needs a mechanism you can state, not only a score. Hand rules
  (shields, locks, swap margins, popularity, membership) are guilty until proven on the sealed set. When two ideas
  tie, keep the one that makes more sense.
- **GATE G, answering the human:** one line per question they asked, first. Then status.

## When the human asks for "a big idea"

Do not answer with a knob. Answer with the biggest error bucket, the idea that attacks it, its price, and what it
costs. If the honest answer is "this needs a new trained model", say so and plan the training.
