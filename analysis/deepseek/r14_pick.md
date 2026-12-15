NO-GO

# R14_PICK — the ranking works; no arm beats its own jitter control

No known arm's public delta beats a same-size random-jitter band, so the 12-14 slots are gambles on
the 0.531 copy, not improvements.

## Defaults rejected

**D1 — top two by public score.** Any leaderboard's first move. Here it separates nothing: three arms
print exactly 0.531, 0.526 vs 0.527 is one rounding step, 12 of 400 lists are active. Rank
P(private > copy).

**D2 — "the ablation gave +0.005, so +0.005 is the edge".** The standard A/B read. Here a same-size
jitter arm reaches +0.024 (27 lists) to +0.088 (333, best of 200), so no delta clears; the delta enters
only as a likelihood over integer flip nets.

**D3 — normal-approximate the delta, or bootstrap the 12 audited lists.** Generic ML. Here 125 public
+ 275 private lists, a flip = exactly 0.0018182 private, public rounds to ±0.001: the public
observation is an exact sum over admissible integer nets, the private count hypergeometric.

## Model, measured

α = **1.387** (Zipf), rank-1 hit **0.488**, absent **0.350**, deep mass **0.0425**: reproduces 0.531
exactly, prices dp(2/4/6) at **−0.0130** against observed −0.013, dpt(23/24/25) at **−0.00011** inside
its observed 0.000 ± 0.001 (out of sample). 333 changed lists = 104 public, and the private count is
hypergeometric over 275 lists, 2.2× the public 125. Tail arms are priced per rank — a truth pushed
down by an insertion at 2/4/6 loses 1/2, 1/4, 1/6 — and in the weak group the answer is rank 1 or
absent, which is why 23-25 is nearly free.

| arm | public | n_r1 | n_tail | P(>copy) | P(=) | E[dpriv] | bar |
|---|---|---|---|---|---|---|---|
| p531xe | 0.526 | 333 | 0 | **0.392** | 0.046 | −0.0039 | +0.088 |
| p531pos | 0.527 | 27 | 0 | **0.185** | 0.141 | −0.0032 | +0.024 |
| p531s, p531c30 | 0.531 | 0 | 0 | 0.000 | 1.000 | 0 | — |
| p531dpt | 0.531 | 0 | 400 | 0.000 | 0.325 | −0.0001 | +0.100 |
| p531dp, p531dvt | 0.518 | 0 | 400 | 0.000 | 0.000 | −0.0111 | +0.100 |

A copy's P is exactly 0 (ties break by submit time), so c30's value is P(tie) = 1; dpt is a free
lottery 118× cheaper than dp, still cannot win. `p531xn` and `p531e1` have scores but no change
counts, so they stay unranked; e1's −0.067 is far outside any jitter band.

## Pair and jitter gate

Best pair **xe + pos = 0.474** (ρ = 0.29 = √(27/333); ρ = 0 → 0.504, ρ = 1 → 0.392). Bracket: xe
0.336 / 0.392 / 0.444, pair 0.437 / 0.474 / 0.583 for history / coin / stage. Jitter bars, best of 200
draws on the same grid, are +0.024 (27 lists) to +0.100 (400); xe's −0.005 falls short of its +0.088,
so 0.392 is a coin prior nudged by noise.

## Submit on 12-14

Both slots: **p531xe + p531pos**. Insurance: p531xe + a copy, same 0.392 chance but keeps the 0.531
floor. Never dp/dvt (certain loss) or a second c30. `r14_pick.py` runs its 10 self-tests on every call;
fill the blank rows in `r14_pick_input.csv` and rerun. `kaggle/` and `HANDOFF.md` untouched.
