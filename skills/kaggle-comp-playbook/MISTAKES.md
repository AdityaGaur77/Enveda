# Mistakes ledger (CASMI26, Oct-Dec 2026)

Each row: what I did, what it cost, the rule now, and the gate in SKILL.md that blocks it.
Numbers are from our own account's submissions (public / private MRR@25, ~125 public and ~275 private molecules,
one rank-1 flip on public = 0.008).

| # | Mistake | Evidence | Rule now | Gate |
|---|---|---|---|---|
| 1 | Treated the 125-item public board as the truth | Public +0.124 over the comp, private +0.016. Public-private correlation 0.20 for public >= 0.40 | The judge is a sealed, test-shaped validation set | A, D |
| 2 | Read 1-2 flip moves as findings | Many "wins" of +0.002 to +0.008 = 0-1 molecule | Under 2 flips = TIE, logged as TIE | A |
| 3 | Dropped our own best line for a public copy | v59 0.453/0.376 -> copied p464 0.470/0.358 (+0.017 public, -0.018 private). Best private 0.379 came on day 13 from our own GLACIER fine-tune | Keep your own trained line alive to the end | B, C |
| 4 | Built doctrine on noise: "fine-tunes never transfer" | ftA swap: -0.012 public (1.5 flips), 0.000 private | Date and evidence on every doctrine; re-check | E |
| 5 | Overruled a leak-free bench with the board | p514-lam0585: bench GO, -0.005 public, +0.007 private | Board overrules validation only at 3+ flips and a known bias | D |
| 6 | Copy chain for 6 weeks | p464 -> p531s: +0.061 public, +0.006 private | Public notebooks are parts, not a base, unless they win on validation | B |
| 7 | Too many one-knob probes | 256 one-knob arms in public notebooks: 6.3% won, max +0.009. The human asked for big ideas ~15 times | 1 in 5 slots for a 3+ flip idea | weekly step 8 |
| 8 | Wrote off "losers" that only lost on public | Our V10-ratio guards: 0.531 public (-0.012) but 0.373 private, same as the 0.543 base | A public loss under 3 flips is a TIE, not a NO-GO | A |
| 9 | Final pick blind to tail changes | 11 of our submissions tied at 0.543 public; their private ranged 0.364 to 0.379. The 0.379 one (tail re-order) was not picked | Rank public ties on the sealed half | F |
| 10 | Never trained a strong new model | Recall study (day 37): misses are same-mass isomers at ranks 1-3; only a better rank-1 judge fixes them | Plan training in week 1 | week 1 step 6 |
| 11 | Never used the unlabeled test inputs | BirdCLEF 2026 winner: noisy-student self-training on test-domain audio was a core gain | Ask in week 1: can we self-train on the test inputs? | week 1 step 6 |
| 12 | Pushes the human could not find | "I don't see them on my account" twice (Dec 11-12) | After a push, give the exact URL and check it lists | ops skill |
| 13 | Long status, unanswered questions | "please answer my questions" (Nov 26); ~14 "status?" requests | One line per question first; status by script | G |
| 14 | Asked small helper models for "ideas" | Got tweaks. The one win (rank-2 swap, +0.009 private) came from a helper's error table | Ask helpers for anatomy, ablations, benches; ideas come from the table | helper skill |
| 15 | Helper GO verdicts on tiny samples | GO on 4 fires; prices on a bench where truths were always in the pool | GO needs a held-out half, a control, ~10+ fires, listed bench artifacts | helper skill |
| 16 | Overwrote a kernel folder by mistake | mkmulti overwrote kaggle/p531dp (Dec 14) | Builders refuse to overwrite (probe.py does) | ops skill |
| 17 | Watchers died on a network error and nobody knew | SSL traceback killed the submit loop | Strict status parse, retry once, a status command | ops skill (babysit.sh) |
| 18 | Bets too small for any judge | 139 of 159 paired tests moved public < 2 flips; inside that band private went the public way 19 times and the other way 19 times (docs/JUDGE_RETRO.md) | Most slots must test changes expected to move 3+ flips; tiny changes are not worth a slot | weekly step 8 |
| 19 | Trusted offline bench GOs at face value | 24 bench GOs averaged +0.0003 on private; benches selected on themselves are optimistic too | Bench GO needs a sealed half; shrink the bench gain (expect about half or less) before pricing a slot | D |
| 20 | Built the pipeline from hand rules | Our final stack: library shields, rank-1 locks, swap margins, popularity and NP priors. The private winner (0.509, from public rank 2,453) banned every one of these; 797 teams on the copied public stack landed near 0.370 | No rule without a mechanism. Prefer a learned component that sees the raw evidence over a threshold. A rule that wins only on the board is overfitting | H |
| 21 | Long narrative docs for agents | HANDOFF.md grew to 2,797 lines. The winner deleted all docs except eval records: agents "narrativize" from docs and drift | Keep docs to eval records and a short status. Make agents read the code | helper skill |

## What went right (keep doing)

- Error anatomy -> rank-2 swap -> r2w -> wcap: the only December private gain.
- Cheap NO-GO checks by helpers saved slots (ISDB was a membership prior; deep rescue priced on the wrong set).
- One-change probes from a base with a known score, verified with a cell diff before push.
