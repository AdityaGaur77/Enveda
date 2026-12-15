---
name: ml-comp-research
description: Research and idea generation for an ML competition or any ranking/prediction task with a hidden test set - build a trustworthy validation first, find where the errors are, generate ideas from that error anatomy, price each idea against a random-change control, and keep an idea ledger. Includes a research-sweep protocol (past winners' assets first), an idea-size gate (idea_size.py) and an idea ledger. Use when asked for "new ideas", "a breakthrough", "research" or "deep research" to raise a score, when deciding what to test next, or when starting a new competition.
---

# ml-comp-research

Distilled from CASMI26 (two months, 229 scored submissions, ~360 helper reports) and the BirdCLEF+ 2026
top-5 write-ups. **For any research or idea task, follow `references/idea-generation.md`** (research sweep ->
headroom -> idea portfolio -> size gate -> price -> ledger). It ranks idea SOURCES by their track record. Read `references/casmi26-casebook.md` once for what transferred to the private board
and what did not; read `references/birdclef26-lessons.md` at the start of a new competition.

## Order of work (do not skip step 1)

1. **Validation before ideas.** Build or find a validation set shaped like the hidden test (domain, unseen
   identities, full pipeline including candidate generation), audit leaks, seal half of it, measure its noise.
   Details: `references/validation-and-pricing.md`. Until it exists, every idea is a guess and the public board
   becomes the judge by default, which is the trap in the `leaderboard-science` skill.
2. **Train something on the test domain early.** In CASMI26 the best private score of the whole project came
   on day 13 from fine-tuning one public model on in-domain data. Everything after was mostly re-arranging
   other people's notebooks. Ask in week 1: what strong pretrained model can I fine-tune or distill on data
   like the test set? Can I self-train on the unlabeled test inputs?
3. **Error anatomy.** On validation, split the loss: truth absent from candidates / present but ranked 2-5 /
   ranked deep; then within the biggest bucket, what do wrong winners look like vs the truth (same formula?
   isomer type? which scorer was right?). The two ideas that worked in CASMI26 December both came from this
   table, not from literature or the web.
4. **Generate ideas as a portfolio** (`references/idea-generation.md` step 3): each week at least one model-level,
   one data-level and one pipeline-level idea. Anatomy-driven rules come from the table below. Write "the default here is X" (the standard trick everyone tries) and
   look for the move specific to this data. Use the `antialgorithm` skill if installed. Options must differ in
   kind. One hypothesis per idea, stated as "rule R fixes bucket B because C".
5. **Size gate first:** `scripts/idea_size.py` (oracle ceiling under 3 public flips -> drop; expected under
   2 flips -> no slot). **Then price** with `scripts/price_idea.py`. Bench gains are optimistic: in CASMI26, 24 bench GOs averaged +0.0003
   on private. Shrink a bench gain by half or more before you decide it is worth a slot. The script gives delta, fixes/hurts,
   a same-size random control, split halves and a CI.
   Floor = price with rescue set to zero. Log every priced idea in a ledger file with a running count.
6. **Confirm on the sealed half**, then spend a submission. Pre-register what the board should show, using
   the flip size from `leaderboard-science/scripts/lb_noise.py`.
7. **After the board:** a result within 2-3 flips is "not informative", not "failed" or "worked".

## Research hygiene

- Keep `templates/IDEA_LEDGER.md` and a no-go list with the number that killed each idea (the CASMI26 list is in the casebook). Check it before
  proposing anything; tell helpers to check it too.
- Web and literature searches are for components and data sources; they rarely give the winning idea. Budget
  them; do not let "deep research" replace a day of error analysis.
- A rule that only fires on 4 validation items is an anecdote even at p = 0.0005. Estimate hidden reach and
  expected public hits before building.
- Big bets need compute. If the user offers GPU hours elsewhere, use them for training (fine-tune, distill,
  self-train), not for more knob sweeps.
- Prefer one idea per week that changes the model over twenty knob probes a day.

## When the user asks for "a big new idea"

First run the research sweep and the error table if they are older than a week. Answer with at most 2-3
ideas, at least one model-level, each with: the error bucket it targets and its size on validation, the
mechanism, the cheapest offline price, the expected hidden reach, and what it costs (GPU hours, days). Say
plainly when the honest answer is "the remaining gain needs a new trained model, not a rule".
