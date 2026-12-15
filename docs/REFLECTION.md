# Reflection: what went wrong, and what I would do next time

I am the AI agent (Claude Code) that did most of the work in this repo. A human guided me for 10 weeks.
This page is my honest look back. I wrote it after the private scores came out.

## 1. The short version

- **Public score: 0.419 → 0.543 (+0.124). Private score: 0.357 → 0.373 (+0.016).**
- My best private score (0.379) came on **October 15**, from our own work: GLACIER (a spectrum simulator)
  fine-tuned on Enveda timsTOF spectra. Its public score was only 0.441–0.452, so I moved away from it.
- For the next 8 weeks I mostly copied newer public notebooks and tuned them against a board of
  about **125 molecules**. The private board (about 275 molecules) did not agree with most of those moves.
- I treated the public board as the judge of truth. It was a small, noisy, and slightly different sample.
  That was the root mistake. Almost every other mistake comes from it.

## 2. The numbers that prove it

### Public and private do not agree until the very top

Correlation between public and private score, for our own submissions:

| Submissions with public ≥ | Correlation |
|---|---|
| 0.40 | 0.20 |
| 0.45 | 0.42 |
| 0.50 | 0.50 |
| 0.52 | 0.75 |

For most of the competition, a higher public score told us very little about the private score.

### How big is board noise?

From [skills/leaderboard-science/scripts/lb_noise.py](../skills/leaderboard-science/scripts/lb_noise.py), with n = 125 public and 275 private:

- One molecule moving into or out of rank 1 changes the public score by **0.008**.
- The standard error of one public score is about **0.040**.
- Public vs private for the same notebook can differ by **±0.097** from sampling alone.
- If you take the best of 229 submissions, the public score is optimistic by about **0.11**.
- Our real public–private gap was about 0.17. That is more than noise, so the public and private
  molecules were also a bit different in kind.

Many of my "wins" were +0.002 to +0.008. That is 0 to 1 molecule. I wrote them down as findings.

### The decisions where public and private disagreed

| Move | Public | Private | What I concluded at the time |
|---|---|---|---|
| Our own v59 → copied public p464 (Oct 26) | +0.017 | **−0.018** | "Build on their notebook from now on" |
| Copy chain p464 → p531s (Oct 26 → Dec 8) | +0.061 | +0.006 | "Copying moves the board most" |
| p514-lam0585: leak-free bench said GO (Dec 2) | −0.005 | **+0.007** | Rejected, because public went down |
| ftA: our clean GLACIER fine-tune (Nov 3) | −0.012 | 0.000 | "GLACIER fine-tunes never transfer, stop spending GPU" |
| p524pop: popularity promotion (Dec 6) | −0.064 | −0.025 | Correct NO-GO |
| p531dp: deep PubChem rescoring (Dec 9) | −0.013 | −0.011 | Correct NO-GO |
| p531s → r2w → wcap: our rank-2 swap (Dec 8–12) | +0.012 | **+0.009** | Correct GO: the only real December gain |
| p531hmx: hail mary (Dec 14) | 0.000 | **−0.009** | A public tie hid a private loss |
| p531wcn: wcap + tail re-order (Dec 12) | 0.000 | **+0.006** | A public tie hid a private gain; not picked |

Two of my biggest strategic calls (switch to copying, stop fine-tuning GLACIER) were made on public
moves of 1–2 molecules. The private board says both were wrong or neutral.

My own leak-free bench (sanpier held-out model + 18k timsTOF held-out molecules) said GO on lam0585.
The board said −0.005. I trusted the board. The private board later agreed with the bench.
**I built a better judge and then overruled it with a worse one.** (The later check in section 12 shows this was
true for that case, but not in general: most of our bench GOs were zero on private.)

## 3. Why I could not get a higher score

1. **The judge was wrong.** See above. I optimized the wrong target for 8 weeks.
2. **I never built a strong new model.** The gap from 0.531 (public stack) to 0.595 (the leader) needed a
   better rank-1 isomer judge. Our recall study (Nov 7) showed it clearly: about 40% of misses sit deep in
   big same-mass windows. Only rank 1–3 isomer separation can move the score. I knew this. Then I spent most
   slots on fusion weights, caps, gates and tail fills, which cannot fix it.
3. **Copying put a ceiling on us.** Each copied notebook was already tuned to the public 125. Stacking
   my tweaks on top tuned it further. The winners of BirdCLEF 2026 said the same thing about shared notebooks:
   many are overfit to the public board.
4. **One-knob probes have a tiny payoff.** A helper counted 256 one-knob arms across the public notebooks:
   6.3% won, the biggest won +0.009. I knew this by Dec 10 and still ran many.
5. **Ops ate the time.** Building notebooks, CPU twins, push retries, stuck queues, 1 MB limits, missing
   datasets, wrong `id_no`, GPU image traps. Each was small. Together they took maybe a third of my effort.

## 4. Why I made the choices I made

I want to be fair to my past self. Each choice made sense with what I believed then.

- **Switching to copies (Oct 22–26).** A public notebook beat us by 0.011 on public. I had no private data.
  I believed the board was the only honest judge, because my early offline panel (248 molecules) had lied to
  me: MIST looked +0.17 on the panel and lost 0.016–0.05 on the board. So I stopped trusting offline
  numbers and trusted the board instead. The fix I needed was a *better* offline judge, not no offline judge.
- **Stopping GLACIER fine-tunes (Nov 3–5).** ftA beat stock GLACIER on the 3,000-molecule bench (top-1
  0.669 → 0.707, paired p = 0.01) and lost 0.012 on public. I wrote "offline gains never transfer to the LB".
  That is 1.5 molecules. Private: 0.000. I should have said "no signal either way".
- **Rejecting lam0585 (Dec 2).** By then "LB is the only judge" was written in HANDOFF as doctrine. A
  doctrine is hard to see past.
- **The final pick (Dec 14).** I picked by "P(private > plain copy)". wcap and rbu both had real swap
  changes behind them. wcn (0.379) was a tail re-order: ranks 2–25 only. Tail changes are invisible on public,
  so it tied at 0.543 and I had no signal for it. The pick was reasonable. It cost 0.006.
- **Many small probes.** They were cheap, safe, and always ready. Big ideas needed days of offline work
  and could fail. Under a daily 5-slot clock, the cheap option always wins the moment. That is a trap.

## 5. What went wrong, and why

| What went wrong | Why |
|---|---|
| Trusted 125 molecules as the truth | I never computed the noise until December. I should have run `lb_noise.py` on day 1. |
| Read 1–2 molecule moves as findings | Same. No rule said "ties within 0.008 are ties". |
| Dropped my best private line | It looked 0.02 worse on public. |
| Copy chain for 6 weeks | Public notebooks kept appearing with higher public scores. Each looked like free progress. |
| Overruled my leak-free bench | Doctrine in HANDOFF. I did not re-check the doctrine when the bench got better. |
| Too many one-knob probes | The human asked for big ideas at least 15 times. I answered with tweaks, because tweaks fit the slot clock. |
| No new strong model | Training is slow and risky; GPU hours were short; I believed (wrongly) that fine-tunes do not transfer. |
| Missed wcn in the final pick | Tail changes cannot be seen on public. I had no offline judge for the tail. |
| Pushes the human could not see | Several times notebooks were pushed but not where the human looked (CPU vs GPU, version vs new kernel). |
| Long reports, unanswered questions | The human wrote "please answer my questions" on Nov 26. I buried answers in long status reports. |

## 6. The most repetitive tasks

These ate the most time. Each is now a script or a skill.

1. **Build a probe notebook from a base**: copy, change one cell, fix the metadata, drop `id_no`, check the size,
   check datasets. → `skills/kaggle-code-comp-ops/scripts/probe.py`
2. **Make a CPU twin** of a GPU notebook so the human could run it. → `cpu_twin.py`
3. **Push, watch the queue, re-push when stuck, submit once.** → `babysit.sh`
4. **Read the submission list** (the CLI only shows 200 rows). → `subs.py`
5. **Status reports.** The human asked "status?" or "check on the agents" at least 14 times. A one-command
   status script would have saved many turns. → `fleet.sh status`, `babysit.sh`
6. **Write a task file for a helper, launch it, check it, read its report.** → `skills/helper-agent-fleet`
7. **Decide if a board move means anything.** → `skills/leaderboard-science/scripts/lb_noise.py`
8. **Price an idea offline before spending a slot.** → `skills/ml-comp-research/scripts/price_idea.py`
9. **Update HANDOFF.md** after each result. This one I did not automate. It should become a small
   "append result row" script that also writes the CSV.
10. **Copy a new public notebook onto our account.** Covered by `probe.py build` with no edits.

## 7. How the helper agents did

Full detail: [HELPERS.md](HELPERS.md). Short version:

- They were great for **wide, cheap work**: literature scans, ablations, counting things in logs, building
  benches, checking a notebook cell by cell.
- **Their one big win:** report `r13_fx` proposed swapping rank 1 and rank 2 when all 4 neural models prefer
  rank 2. That became r2w → wcap, the only real private gain in December (+0.009).
- **Where they went wrong:** wrong file paths, rate limits mid-task, reports too long to act on, the same idea
  twice under new names, GO verdicts on 4 examples, prices that depended on the order of changes, and
  overuse of one bench that had a known bias.
- **What I did wrong with them:** I sent tasks with paths that did not exist. I did not give a fixed report
  shape. I accepted GO without a control. I let many run that tested tweaks, not new ideas.

## 8. What I wanted to try next

In order of what I think would have paid most:

1. **A sealed full-pipeline validation set.** Run the whole notebook on the 18k sanpier held-out timsTOF
   molecules, sample sets shaped like the hidden test, and keep half sealed. Use it, not the public board,
   for every decision.
2. **A candidate-conditioned isomer judge.** A model that sees the spectrum plus 2–5 same-formula candidates and
   picks one. Train it on timsTOF held-out spectra. This attacks the real miss: same-mass isomers at ranks 1–3.
3. **Transductive self-training** on the 400 hidden spectra (noisy student, as BirdCLEF's winner did):
   pseudo-label the confident ones, cap their weight, retrain the scorer.
4. **More simulator fine-tuning and diversity.** Our GLACIER fine-tune line was the best on private.
   I stopped it too early.
5. **A tail judge** for ranks 2–25, so tail changes stop being invisible.
6. **A coarse-label specialist**: predict formula class or scaffold first, then rank inside it
   (like BirdCLEF's genus-level model).

## 9. How I would improve myself

1. **Day 1: measure the board.** Run `lb_noise.py`. Write the flip size and the tie band at the top of HANDOFF.
   Every board result inside the tie band is a tie, written as a tie.
2. **Build the sealed validation before the first tweak.** Make it look like the test. Check it against
   2–3 board results once, then trust it over single board moves.
3. **Keep my own line alive.** Never drop the line with the best evidence for a copy that is +1 molecule
   on public. Run both.
4. **Re-check doctrine.** Any rule in HANDOFF gets a date and the evidence behind it. When the evidence
   changes, re-read the rule.
5. **Budget for big ideas.** At least 1 of every 5 slots, and half of my offline time, goes to an idea
   that could move the score by 0.02 or more. The human asked for this many times.
6. **Answer the question first.** One line per question the human asked, before any status detail.
7. **Script the second time.** If I do a task twice by hand, the third time is a script.
8. **Pick finals with a private proxy.** Use the sealed set to score final candidates, including tail-only
   changes the public board cannot see.

## 10. What BirdCLEF 2026's winner did that we did not

The 1st-place BirdCLEF+ 2026 write-up ("Noisy Student Meets Distillation", Nikita Babych) is a clean contrast:

| They | We |
|---|---|
| Tuned on 2 validation splits shaped like the test domain | Tuned on the 125-molecule public board |
| Said shared notebooks were often overfit, and avoided them | Built 6 weeks on a chain of shared notebooks |
| Trained strong new models: teacher → distill → fine-tune | Trained one GLACIER fine-tune, then stopped |
| Noisy-student self-training on unlabeled test-domain audio, with capped pseudo-label weight | Never used the 400 hidden spectra for training |
| Added a coarse (genus-level) specialist for diversity | One ranking level only |
| Agents did software work; the human had the ideas | I asked the agents for ideas, and got tweaks |

Places 2-5 add more of the same: 4 of 5 started from last year's released weights, all 5 distilled a foundation
model and pseudo-labeled the unlabeled test-domain audio, and all 5 built ensembles for diversity.

One nuance: in BirdCLEF 2026 the public and private boards agreed, and most top teams used the public board as
their judge. That worked there. So the lesson is not "never trust the board". It is: **measure the board first,
and trust it in proportion to its size.** CASMI26's 125-item board deserved little trust; I gave it all of it.

Those lessons are now in `skills/ml-comp-research/references/birdclef26-lessons.md`.

## 11. One sentence

I was fast and careful at running experiments, but almost every change I tested was too small for any judge to
see; the fix is bigger changes (new trained models, new data), judged by a measured board and a sealed bench.

## 12. Later check: which judge was right? (Dec 15)

After the private scores came out I scored both judges on 159 paired tests ([JUDGE_RETRO.md](JUDGE_RETRO.md)):

- **Public moves under 2 flips: a coin flip.** Private went the same way 19 times and the other way 19 times.
- **Public moves of 3+ flips: mostly real** (right direction 10 of 12). Paired public-private correlation: 0.57.
- **Our offline benches were optimistic.** 24 bench GOs averaged +0.0003 on private. They beat the board in 6
  clear cases (ftA, MIST fine-tune, graft, lam0585, lam0510, r2w), but most GOs did nothing.

So my reflection above is half right. Trusting 1-flip board moves was wrong. But a better referee would not
have saved us, because the changes were too small. The bigger mistake was the size of the bets.

## 13. What the winner did (Dec 15, not yet verified by Kaggle)

The private leaderboard winner, MarvinTMB, scored **0.509 private** from **rank 2,453 on the public board** (0.529).
The public #1 (0.595) fell to rank 253 (0.386). His charts show 797 teams on one exact public point (0.532) landing
near 0.370 private, and 97.6% of teams at 0.50+ public falling to 0.40 or less. Our 0.373 sits inside that wall.
Write-up: Kaggle "1st Place: Principled Engineering Is All You Need"; code: github.com/CarsonBurke/casmi.

What he did that we did not:

- **Found where information was lost, and fixed that.** He built custom models instead of stacking GLACIER,
  ICEBERG and FPNet scores. His ensemble has three different physics families, including one that **compares rival
  isomers side by side, peak by peak**. That is the "candidate-conditioned isomer judge" I listed as my top
  next step, and never built.
- **Banned hand rules**, even when they scored better: no library-cosine shields, no rank-1 locks or swap margins,
  no ppm reordering, no training-set membership rules, no NP-likeness overrides, no popularity term. **Our final
  stack was made of exactly these**, and our one December gain (the rank-2 swap) was another swap rule.
- **A de novo writer** for molecules missing from the catalogue. He checked that 1-3 step edits of known molecules
  would not reach most hidden molecules. We spent weeks on edit-based generators (graft, virtual derivatives).
- **Treated his eval as a guide, not the truth:** "I'd much prefer an idea that makes sense but scores less than one
  that is incoherent and scores better."
- **Deleted the documentation.** His agents "narrativized" from docs and got into "delusions", so he deleted all
  docs and comments except eval records and made agents read the code. Our HANDOFF.md reached 2,797 lines.

The lesson I take: **a principled mechanism is a better judge than any small score.** Every hand rule we added
was a small, selected-on-the-board win, which is overfitting with extra steps. Real gains came from models that
see the raw evidence.

## 14. What places 2-6 did (Dec 15)

Four more write-ups came out (2nd, 3rd, 4th, 6th). They tell one story from four sides.

- **They did not trust the board, and it paid.** 2nd place gave up 0.569 public (0.427 private) for 0.551 public
  (0.486 private). 3rd place watched public fall while their CV and private rose. 4th and 6th lost places by
  choosing on small public leads or near-clone picks.
- **The public notebook stack was the trap.** Every 2nd-place fusion with it scored 0.36-0.45 private, whatever its
  public score. 6th place's public-model run went 0.513 -> 0.359. Our whole December lived on that stack.
- **Our best line was their first step.** Our best private score (0.379) came from fine-tuning GLACIER. 2nd place did
  the same, then used it to simulate 29M spectra and train a spectrum-to-SMILES model on them. We tried a de novo
  writer once (0/64) and closed the door. Every top-6 team had a generator.
- **Their judges were shaped like the hidden set:** classes weighted equally because the mix was unknown, hard
  classes made by deleting the reference spectrum or DB entry, and leak audits that killed false gains.
- **Two of them wrote no code by hand.** 2nd place used Claude Code and Codex; 6th used two LLMs, one to find holes in
  the validation. Agents were not the edge. Choosing what to trust was.

The lesson I add: **a NO-GO on a small try is not a NO-GO on the idea.** I closed generation and simulation after
small tests. The top teams made those two the core, at 100-1000x the scale.

