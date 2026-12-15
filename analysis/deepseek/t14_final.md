GO

# T14_FINAL — the two 12-14 picks, and the rule that picks them once the queue scores land

Board of record: **wcap 0.543** = wca = tnc; tnw 0.539; r2w/r2x/wlg/wa25 0.539; the 0.531 public copy
(p531s) is where 1,301 teams sit. Public ≈ 125 of the 400 lists, private = 275. One rank-1↔2 flip =
0.5 MRR = +0.004 public = +0.00182 private (t12_tie calibration u = 0.0040 ± 0.0002); the trio's
+0.012 is exactly +3 net public flips. **Pick by P(private > copy); never the plain copy** — identical
copies get identical private scores and break ties by submit time, so the copy's P(> copy) is exactly 0
and pairing it with anything buys nothing (max(X, copy) = X).

## Defaults rejected

1. **Pick the two highest public scores (or earliest submits) among the 0.543 trio.** The board has no
   resolution left: all three print the same +3 net flips over the same 45-swap core, one flip is one
   rounding step, and the whole ladder 0.531→0.543 sits inside its same-size random-jitter band
   (45 fires: p95 +0.024, best-of-400 +0.040). The ordering must come from the fire ledger, not the tie.
2. **Diversify — pick the two most different kernels.** Under "Kaggle keeps the better of the 2",
   max(X, Y) = X + Δ⁺ where Δ lives only on the lists X does not touch; decorrelation never rescues a
   worse candidate and everything here shares one bet (the 45-swap core, ρ = 1 on it). Slot 2 is priced
   by its disjoint increment's upside E[(Δ)⁺], not by distance from slot 1.
3. **Minimize changes — the fewest-changes variant plus a copy as insurance.** Doubly wrong here: the
   copy is the 1,301-team crowd (wasted slot, see above), and "fewest changes" prices a zero-mean
   increment as pure risk, which the disjoint structure refutes — a tied candidate with any σ > 0 and
   E[Δ] ≥ 0 adds free option value (max never decreases).
4. **Extrapolate r5 fire rates linearly onto the 400.** Rejected as a point estimate: the two reach
   sources disagree (r5-rate +28 extra fires at caps 50/unlimited, v69 reach 0 — t13_caps). Used only
   as scenario bounds; the queue scores, not the extrapolation, decide.

## 1. What each candidate changes vs the 0.531 copy (rank-1 writes)

Cell diffs verified from the pushed notebooks (`t14_cells.py` → `work/t14_cells.txt`; every `sel`
slice, guard line, TNP dataset, neon cell and px block read directly). The only audits on disk
(`work/runlogs/*/c2a_real_audit.json`) are commit-mode dry runs on the 12 visible library molecules —
p531s's shows arm b eligible 5 / fired 5 there — so no hidden fire audit exists; counts are the
cell-diff capacities with the measured eligible bounds (non-weak 13–38, weak 22.5–56.7, arm-a 27–31
of 400). Capacity is an upper bound: if a cap does not bind, the true count is lower and every
marginal below rises slightly.

| kernel | pub | caps a/b-nw/b-w | fires vs copy (capacity) | expected written | other rank-1 levers |
|---|---|---|---|---|---|
| p531s (the copy) | .531 | 15/15/15 | 15 | — (reference) | — |
| r2w | .539 | 15/15/15 | 45 | ~45 (caps bind) | — |
| **wcap** | .543 | 15/30/30 | **75** | 50–75 | — |
| wca | .543 | 25/30/30 | 85 | 60–85 | — |
| tnc | .543 | 25/30/30 | 85 | = wca | **V11→V11-TNP inside e160** (cell 35 pack + v11tnp dataset): fusion/margins move on all 400, can re-decide the fire set |
| tnw | .539 | 15/15/15 | 45 | ~45 | same TNP lever |
| wc50 | queue | 15/50/50 | 115 | 50–103 | — |
| wcu | queue | 15/400/400 | (815) | 50–110 (eligible-bound) | — |
| wc50n | queue | 15/50/30 | 95 | 50–83 | — |
| wc50w | queue | 15/30/50 | 95 | 50–95 | — |
| wcn | queue | 15/30/30 | 75 | = wcap | neon17 tails appended (KEEP1 asserts → rank 1 identical, fail-closed = byte-identical) |
| wcn50 | queue | 15/50/50 | 115 | 50–103 | + neon tails |
| px | queue | 15/30/30 | 75 | = wcap | + up to 15 published-example demotions (r5 reach 0) |
| wcg | queue | 15/30/30 + guard 2.0 | ~50 | 46–50 | removes ~42% of arm-b fires (r5: 10/24) |
| wc50ng | queue | 15/50/30 + guard 2.0 | ~62 | 56–62 | guard on the non-weak-50 arm |
| wc50g | queue | 15/50/50 + guard 2.0 | ~73 | 60–73 | guard on both 50s |
| wcg15 | queue | 15/30/30 + guard 1.5 | ~60 | 55–60 | removes 25% of arm-b (6/24) |

## 2. The r5 price of each change (116 clean lists, md5 halves, 2,000-draw controls)

| increment | r5 fires | fix/hurt | units | halves | control | board read |
|---|---|---|---|---|---|---|
| non-weak 4/4 core (shared by all) | 7 | 4/0 | **+2.0** | +1.5/+0.5 | jitter p95 +1.5, **p 0.042** | +1 flip (r2b) |
| weak 15 (r2w) | 15 | 0/0 | 0.0 | 0/0 | p 0.80 | +1 flip (r2w) |
| wcap caps 15→30, non-weak part | 0 added (eligible 7 < 15) | — | 0.0 | — | degenerate | +1 flip combined (wcap) |
| wcap caps 15→30, weak part | +2 | 0/1 | **−0.5** | 0/−0.5 | p95 0.0, p 1.00 | " |
| wca arm-a 15→25 | unmeasured band; whole arm-a: 9 fires | 0/1 | −0.02 | | p 0.47 | 0 flips (wa25, wca) |
| tnc/tnw V11-TNP (B_replace) | all-220 bench | — | **−0.33** [−0.77, −0.03] | test −0.04 | jitter p95 +0.03 | 0 flips twice |
| caps 30→50/80/∞ (all four + wcn50) | **0 added fires** | 0/0 | 0.0 | 0/0 | degenerate, p 1.00 | pending |
| guard 2.0 (wcg/wc50g/wc50ng) | drops 10/24: 1 hurt + 9 neutral, keeps all 4 fixes | −1 hurt | **+0.5** | 0/+0.5 | random-drop p95 0.0, **p 0.047** | pending |
| guard 1.5 (wcg15) | drops 6/24 | −1 hurt | +0.5 | 0/+0.5 | p 0.10 | pending |
| neon17 tails (wcn/wcn50) | never scored on r5 | — | no price | — | twin anchor only | twin = 0.532 on 0.531, tails only |
| px | **0 reach** (no example at rank 1) | — | 0.0 | — | — | pending, board-only |

The only queue increment with a positive, control-beating leak-free price is the **guard** (+0.5, p
0.047). The only measured-negative one in the queue's direction is the **weak 15→30 band** (−0.5 on 2
fires) — the same slice the cap-50 weak variants would open further.

## 3. P(private > copy) — model output (`t14_final_price.py` → `work/t14_final_price.txt`)

r14_pick posterior unchanged (rounded public delta → per-fire W/N/L posterior → exact private ternary
net over the hypergeometric 125/275 split). Priors: coin = the measured 0-fix record of every knob;
stage = diffuse; history = pessimistic bound.

| cand | fires | d_pub | P(priv>copy) coin | stage | history | E[dpriv] | sd |
|---|---|---|---|---|---|---|---|
| r2w | 45 | +0.008 | 0.809 | 0.727 | 0.449 | +0.0071 | 0.0072 |
| **wcap** | 75 | +0.012 | **0.857** | **0.781** | **0.543** | +0.0111 | 0.0099 |
| wca | 85 | +0.012 | 0.843 | 0.769 | 0.544 | +0.0111 | 0.0105 |
| tnc | 85 | +0.012 | 0.843 | 0.769 | 0.544 | +0.0111 | 0.0105 |

Honest absolute for wcap: **0.54–0.86, centre ≈ 0.8**. wcap's edge over wca/tnc is structural, not
noise: the same +3 net flips over 15 fewer fires is the more concentrated evidence.

Marginal lookup for queue outcomes (coin, stage in brackets) — same public delta, fewer fires wins:

| fires (who) | +3 flips (.543) | +4 (.547) | +2 (.539) |
|---|---|---|---|
| 46–50 (wcg/wcg15) | **0.899–0.904** (0.809–0.812) | 0.952–0.958 | 0.798–0.808 |
| 75 (wcap/wcn/px) | 0.857 (0.781) | 0.921 | 0.761 |
| 85 (wca/tnc) | 0.843 (0.769) | 0.908 | 0.748 |
| 95–115 (wc50n/wc50w/wc50/wcu) | 0.811–0.832 | 0.876–0.898 | 0.718–0.739 |

**A guard variant that merely TIES wcap at 0.543 is the better slot 1** (0.90 vs 0.86): same public
evidence, ~25 fewer fires, and the only r5-positive control-beating increment. Nothing at 0.539 can be
slot 1.

Slot-2 option value vs slot-1 = wcap — E[max(wcap, X)] − E[wcap] = E[(Δ)⁺] exactly (Δ = X's extra-fire
private net, independent of wcap's own by disjointness):

| X (vs wcap) | reach scenario | d_pub | P(Δ>0) | E[(Δ)⁺] | sd | P(pair>copy) |
|---|---|---|---|---|---|---|
| wca | arm-a 16–25, near-certain (9/11 r5 blind eligible; 27–31 hidden) | 0 (tie ×2) | 0.314 | **+0.0009** | 0.0026 | 0.875 |
| wcg | certain (acts on fires the board proved exist) | 0 (if ties) | 0.398 | **+0.0017** | 0.0044 | 0.885 |
| wc50w | coin flip (weak 31–50; v69 says 0) | 0 (if ties) | 0.378 | +0.0014 | 0.0039 | 0.882 |
| wc50 | coin flip (28 = r5-rate; v69 = 0) | 0 (if ties) | 0.405 | +0.0018 | 0.0047 | 0.887 |
| wcu | coin flip (35 = r5-rate) | 0 (if ties) | 0.415 | +0.0020 | 0.0054 | 0.889 |
| wc50n | coin flip (8 = r5-rate) | 0 (if ties) | 0.292 | +0.0008 | 0.0023 | 0.872 |
| any, if it scores +1 flip | — | +0.004 | 0.66 | +0.0024…+0.0043 | — | 0.90–0.92 |
| any, if it scores −1 flip | — | −0.004 | 0.10–0.22 | +0.0002…+0.0009 | — | 0.86–0.87 |

At a tie the cap variants' model edge over wca (+0.0018 vs +0.0009) evaporates once you average the
two reach scenarios (≈ +0.0009 each). Tie-break therefore goes to reach certainty and r5 sign: the
guard is reach-certain and r5-positive; wca's band is the best-measured of the additions; the weak
31–50 band's nearest measured relative is the −0.5-unit weak 15→30.

## 4. THE RULE (execute after each queue score lands)

**R0 — menu.** Scored submissions only, before 12-14. Drop: the plain copy, any kernel that ERRORed,
and any variant its own evidence shows changed nothing (px with `eligible 0` in its log, wcn with a
neon failure → byte-identical to wcap). A byte-identical slot is the one way slot 2 is worth exactly 0.

**R1 — slot 1 = argmax P(priv > copy).** Take the best public score; break ties by FEWEST fires
(lookup §3); among tied candidates require the increment's r5 price ≥ 0 (this is what admits a guard
tie and would reject a tie built on a negative band). Default today: **wcap** (0.857/0.781/0.543).

**R2 — slot 2 = argmax E[(Δ vs slot 1)⁺] at E[Δ] ≥ 0**, reach-certainty first:
guard variant > wca > cap-50 family > wcn > px > tnc. Any candidate that OUTSCORES slot 1 replaces it
(its E[(Δ)⁺] ≥ +0.004, one full flip). Any candidate ≥ 2 flips below slot 1 is out; −1 flip stays
slot-2-eligible only.

**R3 — the three unpriceables are decided by score alone.** tnc (TNP re-decides the fusion everywhere,
including slot 1's own fire margins — no disjoint increment, r5 mean negative): select only if it
OUTSCORES wca/wcap. wcn/wcn50: rank-1 set identical to wcap/wc50 by KEEP1, tails only, twin +0.001 —
option ≤ 0.0005, wasted slot if neon fails; never pair wcn with wcap. px: r5 reach 0, board-only;
only if its log shows eligible > 0 and it did not lose.

**R4 — locks.** Never two byte-equivalent kernels; never the copy; both picks visible as scored in the
final-pick UI before the deadline (this is exactly what excluded tnw/tnc on 12-12).

## 5. Application

- **Now (queue unscored): wcap + wca.** Pair P(> copy) = 0.875 vs 0.857 solo; wca is a strict superset
  (pair floor = wcap), its band is the best-measured addition, and its board tie is measured twice.
- Queue ties wcap at 0.543: **wcg/wcg15 → slot 1** (0.90), slot 2 = wcap (brackets the removal's sign,
  option +0.0017, reach-certain). Cap variant ties → slot 1 stays wcap (0.857 > 0.83), slot 2 = wca
  unless you deliberately buy the cap band's bigger σ (wc50, option +0.0018 under the r5-rate reach,
  0 under v69) — that is the one honest fork, same as t12_pick's.
- Any queue score ≥ 0.547: that kernel becomes slot 1 (0.90–0.96 by fires); slot 2 = next by R2.
- tnw 0.539 and everything below: out (R2); tnc only on a score win (R3).

## 6. Files

- `t14_cells.py` / `work/t14_cells.txt` — the cell-diff verification (all 17 kernels: sel caps, guard
  thresholds, TNP pack, neon, px).
- `t14_final_price.py` / `work/t14_final_price.txt` — the model tables above (reuses `r14_pick.py`
  unchanged; self-tests run on every call).
- Evidence: `work/n1_leakfree_san.json` (increment ledger), `work/t13_caps.json` (cap increments,
  hidden-reach scenarios, 2,000-draw controls), `work/c13_c.json` + `work/c13_c2.json` (guard, arm-a),
  `work/c13_pex.json` (px reach 0), `research/r1213/ft/eval_tnp1.json` (TNP −0.33 [−0.77, −0.03]),
  `work/runlogs/p531s/c2a_real_audit.json` (commit-mode audit shape), HANDOFF.md (board scores).
- Compliance: wrote only under `analysis/deepseek/`; `kaggle/` and `HANDOFF.md` untouched; no push, no
  submit, nothing posted. CONTROL rule: no new arm proposed; every cited increment carries its own
  2,000-draw jitter/random-drop control (§2), and the pick model's jitter bars are in `r14_pick.py`.
