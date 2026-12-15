# Reopening the closed list (job E)

**Base:** `a511-nist`, public LB **0.511** (ref 59076489). **Public split:** ~125 of 400 molecules.
**Metric:** MRR@25 on the InChIKey14 first block. **Noise:** 1 rank-2→1 move = 0.004–0.008; rerun noise ~0.002; a difference < 0.008 is a tie.
**Rank profile (probes 58143973 / 58144575 / 58155287):** rank 1 = 0.440, ranks 2–5 = +0.037, ranks 6–25 = +0.001, ranks 26–50 = 0.000.
That single fact decides most of this report: a tail-only arm is structurally capped at ~+0.001, and a rank-1 arm is the only place a +0.015 idea can live.

**Bottom line.** No closed idea has a credible path to +0.015. A dozen closures are weak enough to challenge; five are worth a retest, and their realistic upside is +0.007…+0.012, not +0.02…+0.04. The best is **cespread** — the only rank-1 arm with a positive leak-free offline CI, killed by a single −0.008 draw worth about one molecule; the held-out re-score I ran (§5a) puts the deployed gate at **+0.0076 (K=3) / +0.0070 (K=6)** with 0.76–0.79 precision and every shard positive. The most *provably* under-tested is **graft** (four of five runs changed zero lists; the fixed run changed rank 2 only), but its real-test fire geometry caps it at +0.005…+0.012. **rrk** has no LB number at all, yet its own report shows the +0.076 headline is measured against a GLACIER-only rerank; against a full-feature reranker it is 0 ± 0.006, so the run is a family-closer, not a bet.

*Sources:* `HANDOFF.md` sections 11-06…12-01, `research/LB_RESULTS_2026-11-12.md`, `EXPERIMENTS.md`, the per-job notes in `analysis/`, and the `*_audit.json` files. No Kaggle, no web, no push/submit was used.

---

## 1. The closure ledger

Legend for **fire** — `n/a`: whole-notebook arm, no appended cell; `none`: no audit/log; `no-op`: audit says changed 0; `tail k`: cell changed k lists but 0 rank-1; `rank1 k`: k rank-1 changes; `commit`: only a commit/CPU run audit exists, not the scored rerun.

### 1a. Rank-1-capable arms (scored)

| # | Idea / variant | Base | LB score (runs) | Fire proof in the scored run | Verdict |
|---|---|---|---|---|---|
| 1 | **rrk** — whole-order LightGBM isomer reranker (`kaggle/nn480-rrk`, cell 27) | nn480-v2np 0.481 | **never scored** (ref 58169903 PENDING 5+ days, then dead) | commit log `RRK DONE molecules 12 reordered 0` (all 12 smoke molecules library-protected) | **FLAG — no LB number, no proof it ever fired on 400; its +0.076 is vs GLACIER-only, 0 ± 0.006 vs the full-feature reranker** |
| 2 | **MIST** re-rank (`p492-mist`, fine-tuned MIST fp, `MR_W 0.75`) | p492 0.492 | **0.481** (1) | 372/400 lists reordered, **0 top-1 changed** | **FLAG — pre-0.511 base; the claimed rank-1 mechanism never fired; the loss is tail damage** |
| 3 | FRIGID v3 (fine-tuned MIST fp, rank-2 insert) | p492 0.492 | **0.490** (1); probe 0.000 (1) | FRIGID ran, merge applied; probe says zero new truths | solid (two independent negatives) |
| 4 | p482 (the 0.482 layers) | nn480-v2 0.480 | **0.461** (2: image 37c6 + original image) | n/a | solid (−0.019) |
| 5 | p482-glA (GLACIER ftA) | nn480-v2 0.480 | **0.452** (1) | n/a | solid (−0.009, fair base with model) |
| 6 | nn480-ctrl (control scorer) | nn480-v2 0.481 | **0.474** (1) | n/a | solid |
| 7 | N-1c test-set network (adopted, not closed) | p487 0.487 | **0.492** (1, adopted) | public cell fired | solid (offline −0.0004; the +0.005 was 1-molecule noise) |
| 8 | **graft overlay v3 / v4** (on p487, pre-cell deploy) | p487 0.487 | **0.478 / 0.482** (2) | overlay, no per-run audit in the ledger | **FLAG — pre-0.511, v4 within the tie band, fire unproven** |
| 9 | oz500v5 (Source D sergiomalv) | oz500 0.486 | **0.477** (1) | n/a | solid (−0.009) |
| 10 | **graft line** — `graft`, `graftu`, `graftu3`, `graftus`, `graftun` | vt509-nist 0.509 | **0.505 / 0.509 / 0.509 / 0.509 / 0.509** (5) | four runs: `class12_skip 395, scored 5, changed 0` (provable no-op); `graftun`: `scored 204, changed 2, rank1 0, rank2 2, top_gscore_ge4 15` | **FLAG — 4/5 runs no-op; the only fixed run changed rank 2 only; base 0.509 not 0.511** |
| 11 | uniqpost (post-VT dedup) | vt509-nist 0.509 | **0.509** (1) | tail permutation only | solid (tail-only, structurally +0.001) |
| 12 | **negmode** (neg-only MetFrag-lite re-rank) | vt509-nist 0.509 | **0.509** (1) | `applied, neg_only 27, scored 27, changed 11, rank1_changed 0` | **FLAG (mild) — cell fired, but rank 1 was frozen by design (`free1=False`, offline said freeing it hurts)** |
| 13 | **cespread** (`a511-nist-csp`, rank-1/2 swap when rank 2 wins every spectrum by gap > 0.02) | a511-nist 0.511 | **0.503** (1, two refs 59128401/59128402) | offline fires 2.0–3.6%; scored-run audit not in the repo | **FLAG — one run, ≈1 molecule, only 2.5–4.6 public fires; my held-out re-score (§5a) says the mechanism is positive** |
| 14 | rr8full (full-window RR8) | a511-nist 0.511 | **0.455** (1) | fired (all lists) | solid (−0.056 ≫ noise; 5th reranker to win offline and lose) |
| 15 | 3rd VT scorer `s3` | a511-nist 0.511 | **0.511** (1) | no audit | solid tie |
| 16 | `alt064` (NPX_ALT_MIN 0.64) | a511-nist 0.511 | **0.511** (1) | no audit | solid tie |
| 17 | **extlib2 Source C** (`ext2`, EXTLIB_TAU 0.78) | a511-nist 0.511 | **0.490** (1) | extlib overlay; precision measured separately | **FLAG — tested at TAU 0.78, a band with ~0 precision; `ext2f85` (0.85) built, never scored** |
| 18 | p505 / p505-nist | p505 0.505 | **0.505 / 0.505** (2) | n/a | solid |
| 19 | p505-keep1 | p505 0.505 | **0.496** (1) | n/a | solid |
| 20 | p500-keep1 | p500 0.500 | **0.496** (1) | n/a | solid |

### 1b. Tail-only / knob arms (scored)

| Idea(s) | Base | LB score (runs) | Fire proof | Verdict |
|---|---|---|---|---|
| p510 family: verbatim, np6, np10, ap8, libn, tnpf, refmis, refmis2 | p505 0.505 | **0.500–0.504** (1 each) | tail reorders | solid (tail-only; consistent −0.001…−0.005) |
| REFMIS (reference-mismatch demotion) | p505-nist 0.505 | **0.501 / 0.500 / 0.503** (3) | tail | solid (−0.002…−0.003, consistent) |
| W_NP `np3` (W_NP 0.3) | vt509 0.509 | **0.499** (1) | tail | solid (−0.010) |
| `nbe50` / `nbe25` / `kmax15` / `lpg1` | vt509-nist 0.509 | **0.509 / 0.508 / 0.508 / 0.507** (1 each) | tail | solid (all ties/noise) |
| `npl05c` (fixed NPL, both sides, W 0.05) | vt509-nist 0.509 | **0.506** (1) | not recorded | **FLAG (mild) — one run within 0.004; the fixed version is a single draw** |
| `npl3` (NPL prior only on virtual rows) | vt509-nist 0.509 | **0.346** (1) | fired, flooded rank 1 | **BUG, not a fair test** — the fix is the row above |
| `fill68` / `nofill` | a511-nist 0.511 | **0.511 / 0.510** (1 each) | fill-block placement | solid (flat, 0.510–0.511) |
[line removed for the public release: account or credential note]
| nn480-v2np20 / np30 | nn480-v2np 0.481 | **0.478 / 0.478** (2) | n/a | solid (NP_W peak at 0.12) |
| p494 (apex-0494 verbatim) | p492 0.492 | **0.122** (1) | fallback file scored | broken deploy, not an idea |
| p487 (base at 11-15) | — | **0.487** (1) | n/a | reference |

### 1c. Never-scored / dry-run arms

| Idea | Base | LB score | Fire proof | Verdict |
|---|---|---|---|---|
| **formula** (hybrid: filter + backfill) | vt509-nist 0.509 | **0.509** — but it was a **dry run** (ref 59029279 uploaded the untouched base) | `formula_audit.json`: `commit dry run: submission.csv untouched` | **FLAG — never actually tested**; panel says the filter changes exactly 0 ranks (see §4), so a retest is worthless |
| **lookup** (rank 1 = the train annotation) | vt509-nist 0.509 | **0.509** (1) | fired 400/400; rank1 == annotation InChIKey 400/400 | **decisive**: the annotation is not the truth; the library channel is dead, not weak |
| **e180lib** (enveda-180 as reference library) | vt509-nist 0.509 | never scored | commit only: `applied, changed 69, inserted 105, best_is_annotation 323`; rank 1 never touched by design | **FLAG — no LB number**, but `extprec_ab` says the overlay fires on 0.07% of queries, all wrong → not worth a slot |
| **vcat / vcatp / vcatw / vcat1 / vcat3** (vendor catalogs) | vt509-nist 0.509 | never scored | commit/CPU twins only (placeholder lists) | **FLAG — no LB number**, but the geometry caps the tail at +0.009 and rank-1 promotion needs ~33% precision (measured 0%) → not worth a slot |
| **selfcal** (hidden-set self-calibration) | vt509-nist 0.509 | never scored | none | **FLAG — no LB number**; it re-tunes a parameter that is already a tie |
| **npl15c** (fixed NPL, W 0.15) | vt509-nist 0.509 | never scored | none | **FLAG — no LB number**; same family as npl05c, upside ~0 |
| **TTA** (test-time adaptation of the v80 head) | a511-nist 0.511 | never submitted | offline n=13: incumbent 13/13, adapted 12/13, delta 0.000 | **FLAG — no LB number**, but the offline effect is exactly 0 and the rerank breaks one |
| **ext2f85** (extlib2 at TAU 0.85 + 1% floor + stereo key) | a511-nist 0.511 | never scored (built 11-30 07:30) | none | **FLAG — the fair variant of extlib2 was built and never run** |
| **formulainj** (frozen-blob injection before the ranker) | vt509-nist 0.509 | never executes | `p5tail_audit.json`: `parent file kept after an error`; no `fi_audit.json` | dead (assert fails; see HANDOFF 06:30) |
| dedup / keep1off / notier2 / t88fn / t88f | a511-nist 0.511 | submitted/queued after 12-01; no scores in the read ledger | — | open, not closures |

### 1d. Offline-closed (no LB run)

These were closed on offline numbers only; they are listed for completeness because Step 1 says "every idea". None is a candidate for a retest on the LB unless the number is both large and leak-free.

| Idea | Offline number | Verdict |
|---|---|---|
| synth (GLACIER fake spectra as training augmentation) | neural holdout MRR 0.660 control vs 0.536 synth / 0.523 synthA (leak-free holdout, 27,383 rows) | solid |
| cooccur (joint LOTUS chemotaxonomy) | joint minus per-molecule prior −0.002 panel; hardbench −0.03…−0.05 | solid |
| SpecBridge | alone 0.11–0.21 vs control 0.35 on clean NP; fusion mostly hurts | solid |
| fptwins (fingerprint twins) | oracle fixing truth-vs-twin +0.010; realistic +0.001 | solid |
| siteloc (site-localisation re-rank) | C vs B +0.0001 [−0.006,+0.006]; B vs A +0.021 (analog similarity) | solid |
| fragpath (fragmentation-path pairs) | 0.000 [−0.004,+0.004]; energy labels carry no signal | solid |
| xinst (cross-instrument transfer) | +0.009 [0.001,0.018], library class only → ~+0.001 LB | solid |
| series propagation between test molecules | structural offsets absent (hexose +162 = 0, glucuronic +176 = 0, …); 70% of partners are position-ambiguous | solid |
| adduct re-labelling | 6.05% of 20,155 misses recover the truth → +0.22% of spectra | solid |
| wide PubChem pool (55.9 M) | frag top-1 0.200 vs incumbent 0.549; ranks 6–25 worth 0.001 | solid |
| 67 M generated-NP library (Tay 2023) | pool-absent truths 0.5% / 2.4%; gate fail (needs 5%) | solid |
| extlib Sources A/B | 26 and 2 of 182,941 structures; overlay fires 0.07%, all wrong | solid |
| formula panel | filter-only MRR identical (0.980/0.988/0.361 by mask); universe-ranked 0.32 vs 0.99 nospec, 0.082 vs 0.361 dbdrop | solid |
| vcat offline | catalog top-1 48.6%, unique-window 99.4%, false alarm 2.99%; break-even q ≈ 3.5%; promote arms 10–16/400 | solid |
| big_isomer | NO-GO: no CCS/RT, F1 +0.0016, all-spectra min −0.03 | solid |
| big_fusion | public 0.511 lines are one frozen bundle (71/142 identical) | solid |
| adduct1 | 95.6% of rank-1 errors are same-formula isomers; wrong-formula only 2.09%; check fires 0.2% | solid |
| N-1c offline | np −0.0004 [−0.0017,+0.0010], tims +0.0007 | solid |
| TTA offline | n=13, delta 0.000 | solid (no LB, but zero) |

---

## 2. What makes a closure weak

The task's four tests are: a single score within 0.004 of base, no proof of firing, a known bug in the tested version, or a base before a511-nist 0.511.

| Flag | Reason | Strength |
|---|---|---|
| **rrk** | 0 LB scores. The kernel sat PENDING for 5+ days and was declared dead; the only audit is the commit log `12 reordered 0`. The offline claim is large on its face — **+0.0759 [0.0609,0.0914]** MRR vs GLACIER-only on np_clean, **+0.0649** tims — but shrinks to **−0.0015…+0.0027** against the full-feature reranker `c_all` (`work/rrk/report.json`), which is the deployment state. | **strong** as a closure (no evidence at all); **weak** as a claim once the comparator is fixed |
| **graft** | 4 of 5 runs are provable no-ops (`class12_skip 395`, `scored 5`, `changed 0`); the fixed `graftun` run reached 204 scored but recorded `rank1 0`, `rank2 2` — the rank-1 arm (0.440 of the score) was never exercised. Base 0.509, not 0.511. | **strong** |
| **cespread** | One run, −0.008, fires on 2.0–3.6% ⇒ **2.5–4.6 public molecules**; a ±1-molecule draw. Offline held-out is **+0.0071 [+0.0011,+0.0125]** (K=6) and my own shard re-score gives **+0.0076 (K=3) / +0.0070 (K=6)**, precision 0.76–0.79, all six shards positive at K=3. | **strong** (single draw; the offline mechanism is positive out of sample) |
| **MIST** | One run, −0.011, on the **0.492** base; 372/400 lists reordered but **0 top-1 changed**. The offline timsTOF gain is +0.044 [0.032,0.057], and the rank-1-only slice is +0.011. The deployed cell reordered the tail (worth 0.001) and never touched the head. | **strong** (pre-base + rank-1 never fired) |
| **extlib2** | One run at **TAU 0.78**, a band where the precision study measures ~0; the precision is 0.74 only at cos ≥ 0.90. `ext2f85` (TAU 0.85 + floor) was built and never scored. | **medium-strong** (wrong setting) |
| **npl05c** | One run, −0.003, within the 0.004 tie band; the *first* NPL version was buggy (npl3 = 0.346); `npl15c` was never scored. But the fixed version did get one fair run. | **medium** |
| **graft overlay v3/v4** | Two runs, −0.009/−0.005, pre-0.511, no per-run audit. The later in-notebook graft line supersedes them, but the closure of the *overlay* is still one/two noisy draws. | **medium** |
| **negmode** | One run, tie, 11 lists changed, `rank1_changed 0`. But `free1=False` was a deliberate offline choice ("freeing rank 1 hurts once RR8 is in the base"), so the rank-1 form was rejected offline, not merely untested. | **weak-medium** |
| **formula** | The only scored run was a dry run; the cell never fired. But the panel says the filter changes exactly zero ranks, and the pure universe ranker is 0.32 vs 0.99 nospec. | **weak** (never fired, but offline says no gain) |
| **e180lib / vcat / selfcal / npl15c / TTA** | No LB number. e180lib and vcat are killed by their own offline geometry; selfcal only re-tunes a tie; npl15c is the same family as a fair −0.003; TTA's offline delta is 0.000. | **weak** as closures, **zero** as retests |
| **fill68 / nofill / s3 / alt064** | Ties, one run each. But these are knobs whose effect is already measured as ≤0.001; a rerun cannot produce +0.015. | not worth a retest |

**Closures that are solid, not weak:** rr8full (−0.056 ≫ noise), FRIGID (0.490 vs 0.492 + probe 0.000), p482 (−0.019 over two images), p510 family (tail-only), REFMIS (three runs, consistent), p505-keep1/p500-keep1 (rank-1 lock hurts), lookup (400/400 annotation probe), big_isomer, big_fusion, adduct1, wide pool.

---

## 3. The power problem (why most closures are one draw)

A public score is 125 of 400 molecules; the per-molecule resolution is 0.008. If an arm changes `m` molecules on the 400 and the public split samples 125 of them, the number of changed molecules that land in the public split is hypergeometric. The script's power block (`graft_reopen.json`, `power`) for a rank-1 rule with precision 0.75 gives:

| fires on 400 | mean public delta | SD | P(observed ≤ +0.004) |
|---|---|---|---|
| 5 | +0.0075 | 0.0072 | 0.31 |
| 10 | +0.0147 | 0.0102 | 0.14 |
| 15 | +0.0222 | 0.0126 | 0.06 |
| 20 | +0.0297 | 0.0143 | 0.02 |

So a single −0.008 with two to five fires is **not** evidence that the idea is negative; it is one draw from a distribution whose mean could be +0.007, and a tie has a 31% chance at five fires (and more at two to four). This is exactly the cespread case, and the held-out re-score in §5a confirms the mean is positive. It is also why the 0.509 ties of graft/negmode/uniqpost are uninformative about a +0.005 arm.

The graft-specific version is stronger: at the observed fire counts the rule **breaks even at precision 0.39** (`power.q0.88.breakeven`; 10.2 fires on the 400 ⇒ 3.2 on the public split), and the panel measures 0.88. A rule that needs q > 0.39 and delivers 0.88 has real margin — the question is only whether the real test supplies the fires, which the audit says it does not at n≥4.

The same arithmetic says a +0.015 idea needs either (a) a rank-1 change on ~2–4 molecules of the public split with high precision, or (b) a systematic tail gain across many molecules — but the tail is only worth 0.001, so (b) cannot reach +0.015. The only route is rank 1.

---

## 4. Ranked retests (at most 5, base `a511-nist`)

Ranking rule: evidence weakness × plausible gain × cost. "Expected" is what the offline evidence says *if the mechanism transfers*; it is not a promise.

### 1. cespread — the only rank-1 arm with a positive leak-free offline CI

- **Exact variant:** `a511-nist-csp` v1 (the same cell: `_CSP_MIN_WIN 1.0`, `_CSP_GAP 0.02`, `_CSP_MIN_SPEC 3`) on `a511-nist`, **two or three scoring runs**. A tighter `_CSP_MIN_SPEC 4 / _CSP_GAP 0.03` would fire less and raise precision, but that variant has not been measured offline — do not use it as the first retest.
- **Evidence:** 0.503 vs 0.511 (1 run, two refs), fires 2.0–3.6% ⇒ **2.5–4.6 public molecules**. Offline held-out **+0.0071 [+0.0011,+0.0125]** (K=6, shards 3–5 + fair); K=3 +0.0065 [−0.0011,+0.0136]. Leak-free? Yes: 18 truth-labelled `rank_rows.parquet` runs, train spectra, rule chosen on shards 0–2 and reported on held-out shards. **My re-score (§5a) confirms it: held-out +0.0076 (K=3) / +0.0070 (K=6) at the deployed gate, precision 0.76–0.79, harm 0.10–0.13, all six shards positive at K=3.**
- **If it works:** +0.005…+0.012. The offline +0.0095 over 1,953 molecules is 0.26 MRR-points per fire, which on the public split's 2.5–4.6 fires is ≈+0.007…+0.012, and the CI's upper end is +0.0125. The observed −0.008 is a tail draw (~2 SD) inside that spread, not a refutation.
- **Decision rule:** GO if the mean of 2–3 runs is >0.511 and at least 3 fires are recorded; NO-GO if both runs are ≤0.509.

### 2. graft — rerun the fixed cell at the gate that can actually fire

- **Exact variant:** `a511-nist-graftun` (`_GR_SIM + _GR_NOSELF`, the union + self-drop version) on `a511-nist`, with the rank-1 gate relaxed from `(4,4.0)` to `(3,4.0)` and the audit required to report `rank1`. If `rank1` stays at 0, stop; do not go to `(2,3.0)`.
- **Evidence:** five runs, 0.505/0.509/0.509/0.509/0.509 vs 0.509; four are provable no-ops. `graftun` reached 204 scored, changed 2 (both rank 2), rank1 0. The panel (§5b) measures the deployed rule at **precision 0.878**, right-at-rank-1 17.3%, wrong-new 0.8%, wrong-in-pool 1.6% (exact5, 43/49). That is the offline number; it is leak-free w.r.t. the rule (truth removed from the measured library, targets from the precursor in prec5/prec10, no model trained on the panel).
- **If it works:** +0.005…+0.012. The panel-precision scaling over the ~8 real n≥4 molecules is **+0.0118 ± 0.0092**; the conservative 2–3-new-truth estimate is +0.005…+0.008. Not +0.116: the panel's 49 fires at n≥4 do not exist on the real test — the audit has 15 molecules at gscore≥4 but only 2 rank-2 changes and 0 rank-1 changes.
- **Decision rule:** the kill condition is `rank1 < 3`. If `rank1 ≥ 3` but the score ties, that is expected (p_tie 0.185 at q 0.88) and keeps the line open; GO for a second run only if `rank1 ≥ 3` and score ≥0.513. This is a *closing* run, not a gold-path.

### 3. MIST — rank-1-only promotion

- **Exact variant:** `a511-nist-mist1`: compute the fine-tuned MIST Bernoulli log-likelihood for the top 5 candidates (positive spectra, per-candidate formula), and **promote the argmax to rank 1 only when its ll exceeds the leader's by a margin**; lock ranks 2–25. The shipped `p492-mist` re-sorted the whole list with `z(-log rank) + 0.75 z(ll)`, which gave the leader a rank prior large enough that **0 top-1 changed** — the rank-1 half of the offline gain was never exercised.
- **Evidence:** 0.481 vs 0.492 (1 run, pre-0.511); 372/400 reordered, 0 top-1; offline timsTOF **+0.044 [0.032,0.057]** (fair, each candidate under its own formula; clean hardbench) and the rank-1-only slice **+0.011**. np (other instruments) +0.000. The hidden test is timsTOF, so the tims number is the relevant one. Leak-free? Yes: hardbench mols excluded from the fine-tune; the fine-tune holdout is sanpier val + hardbench + panel.
- **If it works:** +0.005…+0.011 (1–1.5 molecules). It could also be 0: the tail reorder lost on the LB, and the same score may simply not have the rank-1 precision.
- **Decision rule:** GO if ≥2 rank-1 promotions and the score ≥0.513; NO-GO otherwise.

### 4. rrk — never scored, but its own report undercuts the headline

- **Exact variant:** `a511-nist-rrk`: append the `kaggle/nn480-rrk` cell 27 (whole-order LightGBM over the final 20, features recomputed in-notebook: sanpier nn, bgunshui v2, RR8 fragment features, frag, pop, stock GLACIER), with the `LIB_MAX >= 0.87` protection gate. One GPU run. **Run it as a family-closing run, not a bet.**
- **Evidence:** 0 LB scores (58169903 PENDING/dead); commit `RRK DONE molecules 12 reordered 0`. The headline offline number is **+0.0759 [0.0609,0.0914]** on np_clean (n=1,094) and **+0.0649 [0.0481,0.0819]** on tims (n=590) — but that is `rrk − b_gl1.0`, i.e. against a **GLACIER-only** rerank. Against `c_all`, the reranker that already sees the neural ensemble, the same model is **−0.0015 [−0.0091,+0.0055]** (np_clean), **−0.0038** (np_all), **+0.0027** (tims). `a511-nist` already runs the dual-neural ensemble (`v1 + v80`) and a GLACIER/ICEBERG fusion, so the deployment state is much closer to `c_all` than to `b_gl1.0`. In other words: the LightGBM reordering adds **≈0** once the neural score is already in the pipeline. Leak-free? Yes (held-out hardbench, scaffold CV, no test labels), but the bench truths are library compounds — optimistic.
- **If it works:** **0 ± 0.006**, with a small tail to +0.01. The value of the run is that it converts "never scored" into a real datapoint and closes the reranker family (currently 0-for-5: MIST, FRIGID, RR8 0.455, TTA, and now this).
- **Decision rule:** GO once, because no LB number exists at all. Stop if the audit shows <3 rank-1 changes or the score is ≤0.509; do not repeat on a tie.

### 5. extlib2 — the TAU the precision study actually supports (`ext2f85`)

- **Exact variant:** `a511-nist-ext2f85`: extlib2 Source C overlay at **EXTLIB_TAU 0.85**, with the 1% base-peak floor and the Stage-7 stereo key, no tier 2. The build exists (`kaggle/a511-nist-ext2f85`, pushed 11-30 07:30); it was never submitted.
- **Evidence:** `ext2` 0.490 vs 0.511 (1 run) at **TAU 0.78**, a band where `extprec` measures ~0 precision. The precision is 0.74 at cos ≥ 0.90, 0.25 in [0.80, 0.90), ~0 below 0.78. At TAU 0.85 the expected precision is ~0.4–0.5, near break-even; the overlay changes rank 1 only for a handful of molecules. Leak-free? Yes: the precision is measured on held-out train structures, not the test.
- **If it works:** +0.000…+0.004 (the library tier is a rank-1 overlay, so it is not structurally capped, but the precision is marginal). This is a *cheap* run, not a big bet.
- **Decision rule:** GO if the score ≥0.513; NO-GO on ≤0.511. The queued `t88fn`/`notier2` are the library-knob endgame; do not spend more than one slot on this family.

**Not in the top 5 (flagged but not worth a slot):** npl05c/npl15c (one fair −0.003, upside ~0), negmode (`free1=False` was an offline decision; +0.004 at best), graft overlay v3/v4 (superseded), e180lib (0.07% fire, all wrong), vcat/vcat3 (break-even q 3.5%, 0% precision), selfcal (re-tunes a tie), TTA (offline 0.000), formula (panel zero), fill68/nofill/s3/alt064 (knobs, ties).

### 4b. The top three in `TASK_BIG_COMMON` format

#### A. cespread — per-spectrum disagreement veto at rank 1

- **Mechanism.** Upstream scores average over a molecule's spectra (collision energies/adducts), so a rank-1 candidate that wins the mean but loses on *every individual spectrum* is invisible. The cell computes one untrained MetFrag-lite score per spectrum for ranks 1 and 2 and swaps only when rank 2 wins **every** usable spectrum (share 1.0, ≥ 3 spectra) by a mean gap > 0.02.
- **Oracle upper bound.** At the gate's own fire rate (71/1,953), perfect precision means all 46 rank-2-is-truth fires are swapped and no rank-1-is-truth fire is touched: **+0.0118** MRR. Class-level (a rule that could fire everywhere with perfect knowledge) is **+0.145** (0.2898 rank-2 truths × 0.5).
- **Realistic gain.** Pooled **+0.0095** (K=3) / +0.0054 (K=6); held out **+0.0076 / +0.0070** with precision 0.76–0.79 and harm 0.10–0.13; on the public split's 2.5–4.6 fires that is **+0.007…+0.012**. **Leak-free:** yes — 18 truth-labelled `rank_rows.parquet` runs, train spectra, gate fixed by the deployed cell, evaluated on held-out shards 3–5.
- **Why it differs from what failed.** It is not a reranker (no model, no training, no fingerprint); it is a veto that can only act when the spectra actively contradict the leader. Every failed reranker (MIST, FRIGID, RR8, TTA) re-sorted lists on a learned score and lost to the incumbent's prior; this one leaves the prior alone and only removes an average that no single spectrum supports.
- **Cheap GO/NO-GO.** Already run (§5a, ~2 min CPU). Decision rule for the LB retest: GO if the mean of 2–3 runs is > 0.511 with ≥ 3 recorded fires; NO-GO if both runs are ≤ 0.509. The offline held-out CI already excludes 0, so the only open question is whether the hidden spectra fire as often as the train ones.

#### B. graft — parent-consensus product promotion

- **Mechanism.** For each query, take the top measured + top simulated parent candidates, generate their fragmentation products, and promote the product that recurs across ≥4 parents with a mean modified cosine ≥4 (the deployed gate). A truth that no single library spectrum matched can still be reconstructed from its analogs.
- **Oracle upper bound.** On the real 400 the rule can only fire where a gscore≥4 product exists (15 molecules) and n≥4 (≈8). Even at perfect precision that is **+0.010…+0.020**, so the rule cannot reach +0.015 reliably — its ceiling is the target, not above it.
- **Realistic gain.** **+0.0118 ± 0.0092** if the panel precision (0.878) transfers to those 8 molecules; +0.005…+0.008 conservative. **Leak-free:** yes for the rule (truth removed from the measured library, precursor-derived targets, no training); the caveat is the panel population (dense analog families, median best-parent Tanimoto 0.736), which is easier than the hidden class-3 set.
- **Why it differs from what failed.** It is the only arm in the ledger that creates a candidate that was not in the library at all, rather than reordering existing ones. It does not touch rank 1 unless the consensus is strong (n≥4), and it never relies on a weak single-spectrum match — the exact thing that made extlib2 lose.
- **Cheap GO/NO-GO.** Already run: the panel re-score is in §5b. GO if `rank1 ≥ 3` on the `(3,4.0)` rerun; the panel's precision is settled.

#### C. MIST rank-1-only promotion

- **Mechanism.** The fine-tuned MIST predicts a Morgan fingerprint from the positive spectra; each top-5 candidate gets the Bernoulli log-likelihood of its own bits under its own formula. Promote the argmax to rank 1 only when it beats the leader by a margin; lock ranks 2–25.
- **Oracle upper bound.** For any reranker on the bench, the ceiling is `truth_in_top20 − base MRR` = **+0.350** (np_clean); a rank-1-only rule's ceiling is `0.2898×0.5 + 0.1014×0.667` = **+0.213** (rank-2 and rank-3 truths promoted).
- **Realistic gain.** timsTOF **+0.044 [0.032,0.057]** for the full reorder, of which the rank-1 slice is **+0.011**; the hidden test is timsTOF. **Leak-free:** yes (hardbench molecules excluded from the fine-tune; holdout is sanpier val + hardbench + panel).
- **Why it differs from what failed.** The failed `p492-mist` applied the score as a whole-list sort with a rank prior that made rank 1 immovable (`0 top-1 changed` in 372 reordered lists). The failure was the *fusion form*, not the score: the offline gain was in rank 1 and the cell spent it on the tail (worth 0.001). This variant spends it where it is worth 0.5.
- **Cheap GO/NO-GO.** Re-score `analysis/frigid/mist_rerank.py` with `rank+0.75ll_keep1` (the keep-1 variant is already in the grid) on the timsTOF holdout and require ≥2 rank-1 promotions per 100 molecules with dMRR > 0; <1 h CPU.

---

## 5. The offline tests I ran

### 5a. cespread — the #1 idea (CPU, ~2 minutes)

**What the ledger could not answer.** The scored run was one draw (0.503 vs 0.511) and the offline +0.0095 was pooled over all 1,953 rows, so "one draw" could mean either a real mechanism or noise. The measured rows are frozen (`work/cespread_rows_K{3,6}.csv`), so the test is a re-score: split the 687 InChIKey14 into six disjoint shards, choose the gate on shards 0–2, evaluate on 3–5.

**Method.** Mask = rank 2 beats rank 1 on **every** usable spectrum by a mean gap > 0.02, with ≥ 3 spectra — exactly `_CSP_MIN_WIN 1.0 / _CSP_GAP 0.02 / _CSP_MIN_SPEC 3` in the cell. dMRR = 0.5 × (truth-at-rank-2 − truth-at-rank-1) per row; bootstrap clustered on inchikey14; script `analysis/deepseek/cespread_reopen_test.py` → `analysis/deepseek/cespread_reopen.json`.

**Result (deployed gate, held-out shards 3–5):**

| K | fires / 1,953 | fires on 125 public | pooled dMRR | held-out dMRR | held-out precision | held-out harm | held-out CI90 (per fire) |
|---|---|---|---|---|---|---|---|
| 3 | 71 (3.6%) | 4.6 | +0.0095 | **+0.0076** | 0.762 | 0.095 | [0.15, 0.48] |
| 6 | 39 (2.0%) | 2.5 | +0.0054 | **+0.0070** | 0.789 | 0.105 | [0.13, 0.50] |

Every shard is positive at K=3 (per-shard dMRR +0.0121, +0.0124, +0.0090, +0.0048, +0.0081, +0.0099); at K=6 five of six are positive (shard 0 is exactly 0.0). The loose 2/3 gate is stronger pooled (+0.0118 at K=6) but that is a different rule and not the deployed one.

**Leak-free?** Yes: the rows come from 18 truth-labelled train runs and real train spectra; the gate is the deployed constant, and the held-out evaluation never sees shards 3–5.

**What it decides.** The closure is not evidence against the mechanism. Out of sample the deployed gate is positive on both spectrum counts, with 0.76–0.79 precision against 0.10–0.13 harm, and every held-out shard positive at K=3. The LB's −0.008 is a tail draw at 2.5–4.6 public fires (SD ≈ 0.008), not a refutation. What the test cannot do is prove the hidden test's spectra behave like the train spectra — that is what the two-run retest is for.

### 5b. graft — the #2 idea (frozen panel artefacts, CPU)

The second test is the **graft panel re-score** — the #2 idea and the only flagged idea whose offline surface is frozen and precomputed. (The rrk retest needs a GPU feature recompute and cannot run locally in 3 h.)

**Method** (`analysis/graft/panel_test2.py` artefacts, re-scored by `analysis/deepseek/graft_reopen_test.py` → `analysis/deepseek/graft_reopen.json`):

- 250 `enveda-np-examples` molecules, **all removed from the measured parent library** (the sanctioned `nospec`/`dbdrop`-style panel).
- Parents = union of the top 10 measured (train library) and top 10 simulated (GLACIER spectra of 335k COCONUT structures), interleaved; products generated by the notebook's own `graft`/`graft_iso`; the truth and its tautomer/stereo copies are removed from the parents.
- Targets: `exact5` (exact truth mass, 5 ppm), `prec5`/`prec10` (precursor-derived neutral mass, 5/10 ppm), and the novelty ladder `nov85`/`nov70`/`nov55` (parents with Tanimoto ≥ 0.85/0.70/0.55 to the truth removed before the top 10+10).
- Rule: top product over parents 1–6 by `(n_parents, p_modcos)`; fire at `n_parents ≥ 4 & gscore ≥ 4` (the deployed gate). This is exactly `kaggle/p500/graft_cell.py`'s rank-1 rule.

**Result (panel, 249–250 molecules with products):**

| Variant | fires | right | precision | right-at-rank-1 share | wrong-new / wrong-in-pool | dMRR per 400 (0.75 credit) |
|---|---|---|---|---|---|---|
| exact5 | 49/249 (19.7%) | 43 | **0.878** | 17.3% | 0.8% / 1.6% | **+0.116** |
| prec5 | 47/240 (19.6%) | 43 | **0.915** | 17.9% | 0.8% / 0.8% | **+0.125** |
| prec10 | 47/250 (18.8%) | 42 | 0.894 | 16.8% | 0.4% / 1.6% | +0.115 |
| nov85 | 44/249 (17.7%) | 37 | 0.841 | 14.9% | 0.8% / 3.2% | +0.096 |
| nov70 | 31/248 (12.5%) | 24 | 0.774 | 9.7% | 1.2% / 4.0% | +0.057 |
| nov55 | 20/247 (8.1%) | 10 | 0.500 | 4.0% | 2.0% / 4.0% | +0.008 |

**Leak-free?** Yes for the rule: the truth is removed from the measured library; the deploy-realistic `prec5`/`prec10` targets use the precursor, not the truth mass; no model is trained on the panel. The caveat is the panel itself: it is the easy `enveda-np-examples` set, whose truths have dense analog families (median best-parent Tanimoto 0.736), so the consensus signal is stronger than on the hidden class-3 molecules.

**The crucial transfer check.** The real 11-28 `graftun` commit audit has `scored 204`, `changed 2`, `rank1 0`, `rank2 2`, `top_gscore_ge4 15`. Since `rank2` requires `n_parents ≥ 3`, at most 2 of those 15 cleared n≥3 with a product not already at rank 1; the rest either had n<3 or already had the product at rank 1. So the panel's 49 fires at n≥4 have **no counterpart** on the real 400 at the deployed gate. The panel confirms the *precision* of the rule, not its *deployability*. The realistic gain is smaller: the panel says 52.7% of gscore≥4 molecules clear n≥4, i.e. ≈8 of the real 15, and at the panel precision 0.88 those 8 are worth **+0.0118 ± 0.0092** (`visible_audit.~n>=4 share`) — but only if the panel precision transfers; the conservative 2–3-new-truth estimate is **+0.005…+0.008**. Not +0.116.

**Power of the scored run.** At the observed `graftun` geometry (≈2 rank-2 changes, 0 rank-1), a tie is the only possible result: 0 rank-1 changes ⇒ exactly 0 score change from the head, and 2 rank-2→? moves are worth <0.004. The 0.509 tie therefore does not test the rank-1 claim; it tests a tail-only arm.

**What the test decides.** The graft line's rank-1 arm is *untested*, but the real parent-consensus distribution is much sparser than the panel's. The fair retest (#2 above) is a closing run: if `(3,4.0)` still gives `rank1 0–1`, the line is genuinely closed; if it fires 3+, the panel says the precision could be ~0.87 and the gain is +0.005…+0.012. One honest caveat on the closing logic: even if the rule works, the closing run has only a **19% chance of avoiding a tie** (`p_tie 0.185` at q 0.88), so a tie at rank1 ≥ 3 is a power outcome, not a verdict — only `rank1 < 3` closes the line.

---

## 6. Conclusion

1. **No closed idea plausibly reaches +0.015.** The five retests are worth +0.007…+0.012. The best (cespread) is the only rank-1 arm with a positive leak-free offline CI — and the held-out re-score in §5a confirms the deployed gate at +0.0076/+0.0070 with 0.76–0.79 precision — while the runner-up (graft) is the only one with a measured, well-powered precision.
2. **The most unfair closures are cespread, graft, MIST, rrk and extlib2**, in that order. rrk has the weakest *evidence* (no LB number at all) but the weakest *claim* (+0.076 is vs GLACIER-only; ≈0 vs a full-feature reranker), so it ranks fourth. npl05c, negmode and the graft overlay are mild flags; formula/e180lib/vcat/selfcal/TTA are weak closures but zero-value retests.
3. **The tail-only pattern explains half the ledger.** Every arm that changed ranks 2–25 landed at 0.503–0.510 because that region is worth 0.001. Closing them was correct; reopening them cannot pay.
4. **The reranker family is 0-for-5 on the LB.** rrk is the only member never scored, and its own report (rrk vs c_all ≈ 0) says why the family keeps losing: once the neural score is in the pipeline, a generic reranker adds nothing. Run it to close the family, not because the prior is good.
5. **The only +0.015 route left is new candidate presence (class 3)**, as `TASK_BIG_COMMON.md` says. That is not a "reopen"; it is a new candidate source.
6. **If slots are scarce:** cespread (two runs, cheapest defensible) → graft (one closing run, kill at rank1 < 3) → MIST1 (one run) → rrk (one run, closes the family) → ext2f85 (one cheap run). Do **not** retest rr8full, FRIGID, p510/REFMIS, lookup/formula/e180lib/vcat, adduct1, big_isomer, big_fusion, the wide pool, or the 67M library.

---

## Appendix — files and reproduction

- `analysis/deepseek/cespread_reopen_test.py` — the held-out re-score of the deployed cespread gate (§5a).
- `analysis/deepseek/cespread_reopen.json` — its output: per-gate train/held/pooled stats, per-shard dMRR, cluster-bootstrap CIs.
- `analysis/deepseek/graft_reopen_test.py` — the script that re-scores the panel artefacts and writes the JSON.
- `analysis/deepseek/graft_reopen.json` — the full surface, the deployed-gate table, the power numbers and the break-even table.
- `analysis/graft/panel_test2.py` — the original panel builder (250 molecules, 6 variants; `work/graft/panel2_report.json`).
- `work/graft/panel2_products_{exact5,prec5,prec10,nov85,nov70,nov55}.parquet` — the product tables used.
- Audit facts: `analysis/probes/work/run_graft_commit/graft_audit.json` (no-op run), `analysis/negmode/work/negmode_audit.json` (`neg_only 27`, `changed 11`, `rank1_changed 0`), `analysis/deepseek/work/tta_cell_harness/applied/tta_audit.json` (`changed 2`, `rank1_changed 0`), `analysis/uniqpost/runs/*` (commit/planted/rerun), `analysis/deepseek/work/cespread_measure.json` (offline fire/precision surface).
- `work/rrk/report.json` — the rrk offline study: `np_clean rrk−b_gl1.0 +0.0759 [0.0609,0.0914]` vs `rrk−c_all −0.0015 [−0.0091,+0.0055]`; `tims rrk−b_gl1.0 +0.0649 [0.0481,0.0819]` vs `rrk−c_all +0.0027`. This is the file that demotes the +0.076 headline.
- `kaggle/a511-nist/casmi26-a511-nist.ipynb` — the deployed base's own header: Stage 1 fuses GLACIER/ICEBERG and Stage 2 runs the dual-neural `v1+v80` ensemble, which is why `c_all` (not `b_gl1.0`) is the fair comparator for rrk.
- `HANDOFF.md` lines 1155–2434 (closure ledger), `research/LB_RESULTS_2026-11-12.md` (graft overlay v3/v4), `analysis/deepseek/cespread_notes.md`, `analysis/deepseek/extprec_ab.md`.

No Kaggle API, no web, no push/submit was used for this report. All Python ran with `py -3.11 -I -X utf8`.
