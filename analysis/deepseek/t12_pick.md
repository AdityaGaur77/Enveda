GO

# T12_PICK — which 2 final submissions (12-12)

**Pick 1 `p531r2w` (0.539), pick 2 `p531r2x` (0.539).** All four 0.539 variants are the same bet:
they share the 45 rank-1↔2 swaps that carry +2 public flips over the 0.531 copy, and differ only on
2–15 lists each. Priced at the increment, every one of them has **E[Δ private] = 0.000 within ±0.001**
and **P(private > r2w) = 0.30–0.34** (`r2x` 0.343, `wa25` 0.305), except `wlg` at 0.126 because its
reach on the board is 2 lists. The second slot therefore buys nothing but option value, and the option
is largest on `r2x` (+0.0011 expected private, ≈0.6 private flips, free).
`r2b` is the one candidate that is *strictly* worse (P = 0.13, E[Δ] = −0.0028): it deletes the weak
15-list increment that carries one of the two public flips in the ladder. `wlg`'s added band is
expected ≤ 0 by
mechanism. Nothing here beats a random-sign control on public alone (§5) — the pick is a risk sort,
not a discovery.

## Defaults rejected

1. **Rank by public score.** The obvious move, and it cannot work here: r2w/r2x/wlg/wa25 all read
   0.539, and one public step is exactly one net flip out of ~125 lists. A 0.004 step is inside the
   jitter control on the same 45 lists (p95 = +0.024) — the board has no resolution left. The
   ordering has to come from the private lists, i.e. from the fire sets, which is what §1–3 price.
2. **Diversify the two slots with the most different kernels on the board.** Attractive and wrong:
   the structurally different assets (tnw/tnc, isv, sib, net, max) are unscored, tie, or lose, and
   under max-of-2 selection a lower-expected candidate is never rescued by decorrelation — the pair
   is worth E[max(r2w, X)] − E[r2w], which is monotone in the *increment's* spread, not in distance
   from r2w. §7 lists what actually flips the answer.
3. **Rank pairs by absolute P(beat the 0.531 copy).** Rejected as a ranking statistic: 30–45 of each
   candidate's 45 fires are shared, so the absolute numbers are equal by construction (0.79–0.82) and
   carry no information about the ordering. Differencing against r2w removes the shared bet and prices
   only the lists where the candidates actually disagree.

## 1. Method — price the increment, not the candidate

Exact cell-41 `sel` diff against `kaggle/p531r2w` (all 43 cells otherwise identical):

| variant | change | lists it adds vs r2w | lists it drops |
|---|---|---|---|
| r2x | arm-b vote `all(4)` → `sum≥3` on non-weak; non-weak cap 15→30; weak part filtered back to `_C2_NV==4`, cap 15 | ≤15 extra non-weak 3/4-vote swaps | none (4/4 ⊂ 3/4, and the weak set is rebuilt identically) |
| wa25 | `C2_CAP['a'] 15 → 25` | 10 arm-a swaps (blind lists, margins ranked 16-25) | none |
| wlg | `C2_LIB_GUARD 0.825 → 0.90` | lists with `library_max ∈ [0.825, 0.90)` that then fire | none |
| r2b | `sel` drops the weak term entirely | — | the 15 weak 4/4 swaps |
| wcap | both b caps 15→30 | 15 non-weak + 15 weak (unscored) | none |

Because the added swaps sit on lists r2w does not touch, **the private score difference between a
candidate and r2w is carried only by those lists** — no shared variance, no copula, no ρ. That is
this job's one real modelling gain over the earlier pair tables (`shared_rho` = 1.0 for this family
means the absolute question is one bet, not two; the increment question is a genuinely separate bet).

Units: 400 hidden lists, 125 public / 275 private, score = mean 1/r on InChIKey-14, one rank-1↔2
flip = 0.5 MRR = 0.00400 public = 0.001818 private. Posterior + hypergeometric public/private split
and the rounding-window inversion are `analysis/deepseek/r14_pick.py` unchanged.

**Fire counts.** No hidden-set audit exists on disk (only commit-mode dry runs on the 12 visible
library molecules; the `c2a_real_audit.json` files in `work/runlogs` are those). Counts therefore
come from the caps plus the leak-free region rates, and the two agree:

| arm | cap | leak-free rate (116 lists) | × hidden region | fires | cap binding, measured on the board |
|---|---|---|---|---|---|
| a (ICE-blind) | 15 | no ICE/GL, so not in the bench | — | **15** | `p531c30` (cap 30) scored 0.531 = its parent `p531s` → the set beyond 15 exists and is publicly neutral |
| b non-weak | 15 | 7/24 = 29 % | ×130 non-weak = 38 | **15** | `p531r2d` = cap 30 scored 0.535 = r2b → the set beyond 15 exists and is publicly neutral |
| b non-weak, 3/4 add-on (r2x) | +15 | 2/24 = 8 % | ×130 = 11 → 49 vs cap 30 | **+15** | cap-30 arithmetic; 11 by region rate |
| b weak | 15 | 15/81 = 19 % | ×270 weak = 50 | **15** | `r2w` 0.539 vs `r2b` 0.535: the weak set exists, cap 15 truncates it, its head is +1 flip |

`p531r2w` writes 45 swaps, `r2x` 60, `wa25` 55, `r2b` 30, `wcap` 75; `wlg` 45+X with X unknown (§4
bounds X ∈ [0,6]). §4 varies r2x between 11 and 15 and the ordering does not move. One caveat on r2x: its non-weak cap-30 list is margin-re-ranked over a
3/4 superset, so on the hidden 400 (≈49 eligible > 30) a high-margin 3/4 fire can in principle displace
a 4/4 fire r2w wrote. Public says that did not happen at cap 30 (`r2d` = `r2b`), which is the only
reason the nesting claim above is safe.

## 2. What the leak-free bench says about each increment

`work/n1_leakfree_san.json`, 116 r5-clean lists, md5 halves, 2000 jitter draws (the only evidence
outside the 400):

| increment | fires | fix | hurt | neutral | units | halves | jitter p |
|---|---|---|---|---|---|---|---|
| r2b non-weak 4/4 (shared core) | 7 | 4 | 0 | 3 | **+2.0** | +1.5 / +0.5 | 0.042 |
| r2d 3/4 only = r2x's added band | 2 | 0 | 0 | 2 | 0.0 | 0 / 0 | 0.94 |
| r2w weak add-on | 15 | 0 | 0 | 15 | 0.0 | 0 / 0 | 0.80 |
| r2x total | 24 | 4 | 0 | 20 | +2.0 | +1.5 / +0.5 | 0.011 |
| ISV after r2b | 3 | 0 | 1 | 2 | −0.5 | 0 / −0.5 | 1.00 |

So: every increment *unique to a 0.539 variant* is **0 fix / 0 hurt** in the leak-free measurement, and
the whole positive signal is the 7-fire non-weak 4/4 core that all five candidates share. That is
exactly the `coin` prior — it is the measured posterior, not a convenience choice. It is also why
r2x's total (24 fires, +2.0) is *identical* to r2b's: its own 15 fires contributed nothing.

## 3. P(private > r2w) — the requested table

Increment pricing, coin prior, public 125 / private 275 (brackets in §4). The fires split by the same
hypergeometric draw that splits the 400 lists — n_inc 15 → 4.7 public / 10.3 private, 10 → 3.1 / 6.9,
2 → 0.6 / 1.4 — and `k_priv` below is that expected private count:

| variant | n_inc | k_priv | **P(priv > r2w)** | P(tie) | P(< r2w) | E[Δ priv] | E[max(Δ,0)] | σ(Δ) |
|---|---|---|---|---|---|---|---|---|
| **r2w** | 0 | 0 | **0.500** (reference) | 1.000 | 0 | 0 | 0 | 0 |
| **r2x** | 15 | 10.3 | **0.343** | 0.312 | 0.345 | −0.00001 | **+0.00111** | 0.00311 |
| **wa25** | 10 | 6.9 | **0.305** | 0.389 | 0.305 | −0.00000 | +0.00085 | 0.00245 |
| **wlg** | 2 | 1.4 | **0.126** | 0.748 | 0.126 | +0.00000 | +0.00024 | 0.00099 |
| **r2b** | 15 | 10.3 | **0.126** | 0.188 | 0.685 | −0.00280 | +0.00034 | 0.00359 |
| wcap (off menu) | 30 | 20.6 | 0.404 | 0.191 | 0.404 | +0.00000 | +0.00178 | 0.00470 |
| tnw / tnc | — | — | not priceable | — | — | — | — | — |

`r2w` against itself is degenerate; the informative absolute number for that row is
P(r2w's private > the 0.531 copy's private) = **0.82** (coin), 0.73 (diffuse), 0.45 (pessimistic) — §5.

Read the column honestly: **0.34 vs 0.31 is a coin toss with a 0.31/0.39 tie mass.** The useful part
is the shape, and it is not symmetric between candidates:
- r2x/wa25/wcap: symmetric, E[Δ] = 0 to 5 decimals, σ = 0.0031 / 0.0024 / 0.0047. Pure variance.
- wlg: 75 % tie, and its band is the one place on the board where the rule is *known* to be wrong
  (11 of 12 visible library molecules have the right leader; with the guard open arm b still fires on
  5/11 and 4/11). Expected sign ≤ 0.
- r2b: the only lopsided row. It deletes a 15-list increment that carried +1 public flip, and its
  P(< r2w) = 0.69 is the largest directional statement the board supports.

## 4. Sensitivity — the ordering is not a prior artefact

| prior | r2x | wa25 | wlg | r2b |
|---|---|---|---|---|
| coin (1,1,2) — the measured 0/0 record | 0.343 | 0.305 | 0.126 | 0.126 |
| stage (2.6,2.4,4.0) — diffuse | 0.450 | 0.427 | 0.273 | 0.304 |
| history (3,5,13) — pessimistic bound | 0.249 | 0.238 | 0.141 | 0.196 |

Public fraction 133/267 instead of 125/275: r2x 0.340, wa25 0.300, r2b 0.132 — no change.
r2x increment 11 (region rate) instead of 15 (cap arithmetic): P = 0.315, E[max] = +0.00091 — still
first among the selectable ties. For r2x to fall below wa25 the increment would have to be ≈2 fires,
which the non-weak region rate (7/24 = 29 % → ≈38 eligible of ≈130 hidden non-weak lists) rules out:
the cap-15 → cap-30 step must admit about 15, and even the region rate's 11 keeps r2x on top.

`wlg` cannot be bounded from the bench (no `library_max` there), so price its reach directly: X = 0 →
byte-identical to r2w (pair value 0); X = 1 → E[max] +0.00013; 2 → +0.00024; 3 → +0.00034; 6 →
+0.00059, with P(> r2w) still only 0.249 and half the mass tied at X = 6. Every value is below r2x's
+0.00111, so it never becomes the better second pick.

The `history` prior is the only one that reverses the *absolute* order (r2x 0.457 >
r2w 0.448), and it does so by assuming a fire hurts more often than it helps, which the 4/0 bench
record contradicts.

## 5. The absolute question, and why I would not bet the medal on it

P(r2w's private > 0.531's private) is 0.82 under coin, 0.73 diffuse, 0.45 pessimistic. The reason the
spread is that wide is the jitter control, which every candidate fails at the public level:

| fires | observed public Δ | random-sign p95 | best of 400 draws |
|---|---|---|---|
| 45 (r2w's whole ladder) | +0.008 | **+0.024** | +0.040 |
| 30 (r2b) | +0.004 | +0.020 | +0.028 |
| 15 (one increment) | 0.000 | +0.012 | +0.020 |

The 0.531 → 0.535 → 0.539 ladder is two net flips on 45 lists; random sign assignment on the same 45
lists reaches +0.024 at p95. **Public cannot establish that the family beats 0.531.** The only
out-of-sample evidence is the leak-free 7 fires 4 fix/0 hurt with consistent halves (+1.5/+0.5) and
jitter p = 0.042 — marginal-positive, one arm, one bench. That is why this report is a *sort*, and
why the honest absolute is "somewhere in 0.45–0.82, centre ≈0.7", not 0.82.

(Sanity check on the model: these absolute numbers reproduce the pre-tie pick table in
`research/r1210/R6_FOR_MAIN.md` line 41-44 — r2b 0.67 here vs 0.69 there, r2x 0.79 vs 0.82, r2w 0.82
vs 0.86. Same ordering, same magnitude, computed before any of the ties existed.)

None of that weakens the pairwise ordering: those numbers condition on a *within-ladder* comparison
where the increments' public deltas are exactly 0 (or −0.004), which is informative even when the
ladder's total is not.

## 6. Who not to pick, and why

- **r2b / r2d / isv (0.535).** r2b ⊂ r2w with the weak term deleted: P(r2b > r2w) = 0.13,
  E[Δ] = −0.0028, and it is the only candidate on the board that *removes* a swap that had produced a
  public flip. r2d = r2b + the 3/4 add-on, which the bench measured 0/0 and the board 0.000, so r2d
  inherits r2b's deficit: not a hedge, a subset. isv adds 3 fires 0 fix/1 hurt in the leak-free run
  (−0.5 units) and tied publicly.
- **wlg.** Its increment is the only one with a known-negative mechanism (library-matched lists where
  the leader is usually right) and its reach is unmeasurable on the leak-free bench (no `library_max`
  there). If it touched 0 lists it is byte-identical to r2w and the second slot is wasted; if it
  touched 6, E[max] is still only +0.0006, half of r2x. Both ends lose.
- **tnw / tnc.** Not a pick: **unscored**, so they cannot be selected as final submissions at all.
  Independently they price negative (r5 `B_replace` −0.33 units, CI −0.77..−0.03, test half −0.04)
  and the nesting argument does not even apply — cell 37 swaps V11→V11-TNP inside the e160 fusion, so
  the list order can change on all 400 lists, not on a handful. No increment, no P(> r2w), no pick.
- **wcap.** Best E[max] among the priced variants (+0.0018, 20.6 private lists) but never submitted →
  off the final-pick menu. See §7.

## 7. Recommendation

1. **`p531r2w` — slot 1.** 45 swaps, the only composition in which every increment is non-negative:
   the +2.0-unit non-weak core, the weak 15 (0/0, +1 public flip), arm a (+1 public flip). It is the
   reference the whole board was measured against.
2. **`p531r2x` — slot 2.** Strict superset of r2w on rank-1 swaps (3/4 ⊇ 4/4 on non-weak, weak set
   rebuilt identically), 60 fires, and the largest E[max] among candidates that are on the menu and
   have E[Δ] ≥ 0: **+0.0011 expected private ≈ 0.6 private flips, free.** Its own 15 fires are 0/0 on
   the bench, so the downside is capped at the coin-flip it already measured.

Slot order is irrelevant — Kaggle scores both and keeps the better — so there is no cost to putting
the conservative one first.

**This supersedes the second-pick rule in `research/r1210/R6_FOR_MAIN.md` line 50** ("pick 2 = the
tied probe with the fewest extra changes … less private risk"). That rule prices extra changes as pure
risk, which is only correct if the increment is *negatively* expected. Measured, it is not: the added
bands are 2 fires 0/0 (3/4), 15 fires 0/0 (weak) and 0 public flips on four independent probes. Under
"Kaggle keeps the better of the 2", zero-mean variance in slot 2 is an option, not a risk — the
fewest-changes rule would throw away +0.0011 expected private to avoid a cost the bench says is zero.
If you reject that reading and believe a fire is likelier to hurt than help (the `history` prior), the
fewest-changes rule comes back and slot 2 = `wa25` — that is the one honest fork in this decision,
and `r2b` is not on either side of it.

**Contingencies, in priority order.**
- If `p531wcap` gets a real score ≥ 0.539 before the deadline, slot 2 → `wcap`: same E[Δ] = 0,
  σ = 0.0047 vs 0.0031, i.e. E[max] +0.0018 vs +0.0011. Its added weak cap is the one untested
  direction whose leak-free record (15 fires 0/0) does not argue against it.
- If `p531tnw`/`p531tnc` score ≥ 0.539, that is a signal *against* the leak-free bench (which prices
  them −0.33 units), not a reason to pick them: they are a different lever (e160 fusion replacement,
  all 400 lists) and this report has no increment model for them.
- If the pick has to be locked before any new score, do not substitute r2b/isv/r2d "for safety": they
  are subsets of r2w, and max-of-2 cannot gain from a subset.
- Verify both chosen versions appear as *scored* submissions in the final-pick UI before 12-14; the
  menu lists scored submissions only (which is the whole reason tnw/tnc are out).

## 8. Files

- `analysis/deepseek/t12_pick_price.py` (this job's model, reuses `r14_pick.py` unchanged) →
  `analysis/deepseek/work/t12_pick_price.txt` (all tables above, reproducible:
  `python analysis/deepseek/t12_pick_price.py`).
- Evidence: `work/n1_leakfree_san.json` (leak-free fire ledger, 116 lists), `work/r5_clean150.parquet`
  + `research/r1213/ft/hold_keys.txt` (the 116), `work/n1_isv_audit.json` (cap/guard audit shape),
  `analysis/deepseek/t12_tie.md` (the tie mechanism and the u = 0.004 calibration),
  `kaggle/p531r2{w,x,b,lg,wa25,wcap}` cell 41 (the exact `sel` lines), `HANDOFF.md` (board scores),
  `research/r1213/ft/eval_tnp1.json` (tnw/tnc price).
- Rule compliance: report only under `analysis/deepseek/`; no write to `kaggle/` or `HANDOFF.md`;
  no push, no submit, nothing posted.
