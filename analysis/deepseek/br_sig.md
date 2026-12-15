NO-GO

# BR_SIG — new rank-1 decision signals priced as rank 1<->2 swap gates on the non-example lists

Task: price ICE/GL simulated-spectrum agreement, fragment-explanation coverage, CE-ladder consistency and
adduct-set consistency as rank 1<->2 swap gates beyond the 4-scorer neural agreement, on the r5 clean
150+39 and r8 timsTOF 104 non-example lists (brief 1211). Report = analysis/deepseek/br_sig.md.

**Verdict: NO-GO for all four families.** On the honest context (leader quality matched to the board,
top-1 44 % vs the board's ~49 %) every new gate prices at 0.00 or negative; the only positive prices live
either on a context whose leader is too weak to map to the board, or on the r5 GNPS/MassBank stratum that
does not transfer to the hidden timsTOF/enveda domain (r8: zero fires for every variant). The one signal
with a positive stress-test price (S1) is already absorbed by the board's e160 fusion, which weights
ICE .25 / GL .25 (or .34 single) into the very ranking the swap acts on — the offline gate can only
re-derive it. Details and prices per family below; three exact-change ideas at the end, all priced <= 0.

## Defaults rejected
1. **Add each new signal as a 5th voter in the fused score and re-rank offline.** The obvious move.
   Rejected: offline re-rank benches lie on example-like queries (brief rule), and the only family that
   ever won on the board is a *rank-1 swap gate*; a 5th voter also re-orders ranks 2-25 (KEEP1 territory,
   closed). Priced every signal as a 1<->2 swap gate instead. (Fits here because: the r2b win IS a swap
   gate, so pricing must be in the same currency.)
2. **Compute the features on the visible test.parquet runs** (out_v65/66-sim*, the cespread_* shards, the
   adduct1_* rows). Rejected: the visible file is train copies — example-leaked; the brief requires the
   r5/r8 non-example lists. (The cespread CE-spread result — unanimous-share rule d +0.011 p 0.999 — was
   exactly such a leaked-file price, which is why S3 was re-priced here from scratch.)
3. **Score the full 2000-candidate pools with ICEBERG/GLACIER and report top-1/top-25.** Rejected: that is
   the r5_deep / r8 job, already closed. A decision gate only ever compares the incumbent rank 1 with rank
   2, so sims were computed on the fused top-25 per list (15.2 k GLACIER + 15.2 k ICEBERG predictions, not
   600 k), and the unit of evidence is the swap W/L. (Checks: not portable = priced per-family below; not
   the default = the default was a retrieval bench, r5_deep; why here = the task is a decision gate.)

## Data and baseline (measured)
- Lists: r5 150 clean GNPS/MassBank (73 truth-in-prefix at depth 300), r5x 39 extra leak-clean (24), r8
  timsTOF 104 enveda-180 held out of the V-model CV (13). Baseline ranking = the e160 4-scorer z-fusion
  (V10 .48 / V9 .22 / CP .16 / V11 .14) over the scored prefix — the fusion r5_deep validated (top-1
  46.4 %, MRR@25 0.581 on the 110 truth-in lists here).
- ICEBERG and GLACIER were run locally (ext/ packages, py3.14 CPU, --any-rdkit, 6 threads; the pinned
  RDKit 2025.03 wheel is manylinux-only so 2026.03 was used — Kekulize caveat, applies equally to every
  candidate within a list, so within-list gate comparisons stay fair): 15,198 predictions each, 0
  prediction failures, 228/230 covered lists scored (the 2 misses are Au/Mg organometallic candidates,
  outside the simulators' element set).
- Two swap contexts priced (both over the same deduped fused top-25 window, swap cell semantics):
  - **six** (primary): the arm-b 6-scorer fused ranking (ICE .25 GL .25 + neural .22/.10/.10/.08; one-of
    .34 + .14/.14/.12; blind .48/.22/.16/.14). Leader top-1 44.4 % ≈ board ~49 % → board-comparable units.
  - **sangl** (stress test only): z(sanpier) + 1.0·z(GL) inside the window — the an_swap / r5_swapbench
    composite. Leader top-1 16.2 % — rescues are easy, breaks rare, so its numbers read as gate *precision*
    only, never as board units.
- Pricing template = research/r1211/r3_rule.py: swap rank 2 to rank 1 on gated lists; rescue +0.5 units
  (truth at rank 2), break −0.5 (truth at rank 1); placement-jitter control (same fire count, random
  eligible lists, 2000 draws, mean + p95); md5 50/50 halves; score-noise jitter control per SKILL_RULE
  (N(0,σ) on the gate's decision value, σ fit-selected on the fit half over a grid, 100 draws, test half).

### Context caveat (why the reference gates fire so little offline)
Against a baseline that is the argmax of (mostly) the same scores that cast the votes, a 4/4 neural
disagreement is near-circular: on six, the reference 4/4 rule has 5 fires (vs ~11/60 lists on the v69
bench, where the baseline list is the full pipeline output; the board's arm-b fires come from post-VT/STRAT
leaders that cannot be reproduced offline). Consequences: (a) six-context prices of N44-gated variants are
lower bounds on reach; (b) the discriminating measurement for the NEW signals is the standalone gate (swap
when the signal alone prefers rank 2), which is exactly the "beyond the 4-scorer agreement" question.

## S4 — adduct-set consistency: NO-GO (structural zero reach)
Implied neutral mass per adduct row ((prec − Δ)/mult for [M+H]+ [M-H]- [M+Na]+ [2M+H]+ [2M+Na]+ [2M-H]-
[M+NH4]+ [M+CH2O2-H]-), candidate exact mass from RDKit:
- Reach: 135/293 lists have ≥2 usable adduct rows (r5 24, r5x 8, r8 103 — the timsTOF dimer rows).
- The truth molecule explains ALL its adduct rows within 20 ppm in 38/38 truth-present multi-adduct lists
  (0 failures) — the arithmetic is sound (sanity: MassBank [M+H]+ 313.107 vs truth 312.0997+1.0073 ✓).
- But the gate cannot fire on a 1<->2 swap: **0/108 eligible lead/challenger pairs differ in formula** (the
  fused rank 2 is always a same-formula isomer; same formula = identical exact mass → both explain the same
  rows). In the only 2 lists where the leader is adduct-inconsistent, the rank-2 challenger is too
  (0 "lead-bad, chal-ok" cases). Fires 0 at every tolerance (2/5/10/20/50 ppm), net +0.00.
- Same verdict family as the closed adduct1 probe (fire 4, gain 0 on visible runs). **Structural, not
  statistical.**

## S1 — ICE/GL simulated-spectrum agreement: NO-GO as a board change (absorbed + no r8 reach)
GL-only preview, then ICE+GL final (all numbers from brsig_price_final.json; "sims agree" = every simulator
present on the pair z-prefers rank 2, margins over the context's own top-25 z):

| gate | fires | resc/brk | net | jitter mean/p95 | fit / test |
|---|---|---|---|---|---|
| six · REF_N44 (4/4 neural) | 5 | 2/1 | +0.50 | −0.21 / +0.50 | +0.50 / 0.00 |
| six · N44 + fused>0 (= arm b) | 0 | — | 0.00 | — | — |
| six · S1b all-sims-agree standalone | 7 | 1/1 | **+0.00** | −0.30 / +1.00 | 0.00 / 0.00 |
| six · S1c any-sim-agrees standalone | 11 | 1/1 | **+0.00** | −0.46 / +1.00 | 0.00 / 0.00 |
| six · S1 veto / expand of N44 | 5 / 7 | — | +0.50 / +0.00 | — | — |
| sangl · S1b standalone | 24 | **8/0** | +4.00 | +0.08 / +1.50 | +2.00 / +2.00 |
| sangl · S1 strict (N44 AND sims) | 8 | 5/0 | +2.50 | +0.04 / +1.00 | +1.50 / +1.00 |
| sangl · REF_N44 | 25 | 6/2 | +2.00 | +0.12 / +1.50 | +2.00 / 0.00 |

- Noise-jitter control: six clean +0.00 vs its fit-selected noise +0.23 — nothing to protect. sangl clean
  +4.00 vs +1.77 (2.3×) — the precision is real *on that context*.
- Per set: the sangl gain is entirely r5 (21 fires, 8 rescues) + r5x (3 fires, 0/0); **r8 contributes 0
  fires in every S1 variant in both contexts** — the hidden-like timsTOF/enveda stratum shows no reach.
- Why the sangl gain is not a board change: the sangl leader excludes what the gate votes with; on the
  board the e160 fused ALREADY includes ICE/GL at .25/.25 (.34 single). The gate re-derives "follow the
  sims against a list that ignored them" — a decision the board made when it adopted e160. The honest
  marginal price of adding the gate on top of the board's own fusion is the six-context number: +0.00.
- Hidden-fire arithmetic: 78 covered non-weak low-lib hidden lists × 7/212 ≈ 2.6 fires; even all-rescue
  best case ≈ +1.3 units ≈ +0.002 board, halves 0.00/0.00. Below the +0.004 win bar.

## S2 — fragment-explanation coverage: NO-GO (anti-predictive on the honest context)
Coverage = observed normalized intensity matched by the candidate's predicted peaks (binary credit,
0.01 Da / 20 ppm, runner clean_peaks semantics). The feature is healthy (truth covers 0.404 vs 0.342
mean), but the *margin* points the wrong way:

| gate | fires | resc/brk | net | fit / test | noise-jitter |
|---|---|---|---|---|---|
| six · cov margin > 0 standalone | 17 | 1/7 | **−3.00** | −1.50 / −1.50 | clean −3.00 vs noise −0.74 |
| six · count-coverage > 0 standalone | 13 | 1/4 | −1.50 | −0.50 / −1.00 | — |
| six · N44 AND cov > 0 (t = 0/.02/.05) | 0 | — | 0.00 | — | — |
| six · S2 veto of N44 (drop cov≤0 fires) | 1 | 1/0 | +0.50 | +0.50 / 0.00 | — |
| sangl · cov > 0 standalone | 19 | 7/1 | +3.00 | +2.50 / +0.50 | clean +3.00 vs noise +0.56 |

The incumbent already explains the spectrum better — the e160 fusion (and the scorers behind it) absorb
this signal, and what the margin adds is inverted (both halves agree at −1.50). The apparent sangl value
is the weak-leader rescue-ease artifact the context check predicts. Shipping S2 standalone would cost what
r2b won (−3.0 units ≈ −0.004 board at the +3.0 ⇒ +0.004 rate).

## S3 — CE-ladder consistency (r8): NO-GO (no traction, no power)
Ladder margin = [sim(20 eV) − sim(60 eV)](challenger) − same(leader): a wrong incumbent should lose more
across the ladder (high CE reveals discriminating fragments). GLACIER/ICEBERG per-CE sims:

- six · ladder > 0 standalone: 3 fires 0/0 (+0.00, jitter p95 +0.50); N44-gated: 0 fires (N44+fused has 0
  fires anyway). cov-ladder same (3 fires 0/0). sangl: 0 fires.
- The direction is wrong more often than right: the incumbent (whose selection already used CE-merged sim
  evidence) usually has the flatter ladder, so the gate almost never fires.
- Power ceiling: r8 has 13 truth-in-prefix lists at depth 300; even a perfect gate could show a couple of
  units. The cespread shape (unanimous over the 6-CE visible-file ladders, d +0.011) does not transfer to
  a price here — that was the leaked bench. The r2w probe already tests the weak-stratum swap this would
  have modified. **Re-price only if a deeper r8 (full-2000 scoring, 104/104 truth-in) is built anyway.**

## Ideas (at most 3, each = one exact change on p531r2b + price + risk) — none recommended
1. **Arm-b sim-agreement gate**: in the r2b arm b, additionally require every available ICE/GL z-margin
   (chal − lead over the final top-25) > 0. Price: offline the condition never binds beyond fused>0
   (N44+fused fires 0 on six; the bench cannot see arm-b's post-VT/STRAT fires), sangl stress-test
   precision 5/0 on 8 fires but 0 r8 reach. Expected board ≈ +0.000. Risk: it only removes fires from a
   rule that won +0.004 — the asymmetric downside is real, the upside unmeasurable offline. Do not ship.
2. **Sim-agreement standalone expansion** (arm b also fires when all available sims agree, without neural
   4/4): price on the honest context 7 fires 1/1, net +0.00 (jitter p95 +1.00, halves 0.00/0.00), r8 0
   fires. Expected board ≈ +0.000..+0.002 best case. Risk: dilutes the neural-agreement family that is the
   only proven winner; no evidence of gain. Do not ship.
3. **Fragment-coverage veto / CE-ladder / adduct gates**: prices −3.00 (S2 standalone, would cost ~0.004
   board), +0.00 (S3, 3 fires 0/0), +0.00 (S4, structurally 0 reach: 0/108 diff-formula pairs). Do not ship.

## Reproduce
- `analysis/deepseek/brsig_build_inputs.py` → bench master table + runner inputs (work/brsig_*.json/pkl)
- `analysis/deepseek/brsig_ice_runner.py` / `brsig_gl_runner.py` (ext/ packages + detail-pickle extension)
  → work/brsig_{ice,gl}_out*.json.detail.pkl (ICE ran in two chunks: 178 + 115 mids, merged in features)
- `analysis/deepseek/brsig_features.py` → work/brsig_feats_{ice,gl}.pkl (sims, coverage, per-CE)
- `analysis/deepseek/brsig_price.py` (Bench, adduct S4), `brsig_price2.py` (contexts, gates, jitter),
  `brsig_final.py` → work/brsig_price_final.json (all numbers above), `brsig_price_glonly.json` (GL half)
- Runs: ICE 2×(15 min load + ~25 min predict), GL 82 min, both py3.14 CPU 6 threads.

## Caveats
- Offline pricing of N44-gated variants is a lower bound on reach (no pipeline list offline); the
  standalone gates are the primary instrument and they are 0/negative on the honest context.
- RDKit 2026.03 vs the pinned 2025.03 (Kekulize) — within-list comparisons unaffected; absolute sim values
  may differ slightly from panel-exact runs.
- r8 power: 13/104 truth-in-prefix at depth 300. A full-2000 r8 scoring would lift this to 104/104 and is
  the one follow-up that could change the S1/S3 verdicts; at present every r8 cell is 0.
- No push/submit, nothing outside analysis/deepseek/ touched, per brief.
