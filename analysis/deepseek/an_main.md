# AN_MAIN — analogue voting on the main list (ranks 1-5): λ arms and the deployed analogue term

Read: `TASK_AN_MAIN.md`, `budget.md`, `strongbase.md`, `analog.md`, `analog_audit.md`, `series.md`;
`work/out_v66-sim{0..5}/rank_rows.parquet`, `work/msgpt/sim{0,1,2}_test.parquet`;
`analysis/deepseek/work/anlib/train_full.npz` (built by `an_lib_build.py` with the notebook's own
`load_library`); `kaggle/v66-sim{0,1}/casmi26-v66-sim{0,1}.ipynb` (cell inventory).

## Verdict: **NO-GO** — no λ change and no analogue term

1. **Raising λ does not help, and hurts above 0.5.** On the list the cell actually consumes (`final_rank`,
   the submitted order), the shipped λ 0.35 sits at the top of the grid: λ 0.25 is +0.0002 (a tie), λ 0.45
   −0.0020, λ 0.5 **−0.0047** [−0.0092,−0.0010], λ 0.75 −0.0068 [−0.0142,+0.0005], λ 1.0 **−0.0132**
   [−0.0216,−0.0054]. Above 0.25 the point estimate falls monotonically, and the CIs at λ 0.5 and 1.0 are
   below 0. On the pre-fusion `fused_rank` base the λ 0.5 delta is nominally **+0.0028** [−0.0018,+0.0076]
   (the sign flips, the size is noise), and both bases reject λ 1.0 — **no arm on either base has a positive
   CI.**
2. **The deployed analogue score is not a useful extra term for the main list.** With
   `z(-log rank) + 0.35·z(N) + μ·z(A)` (A = MS2Query max-pool `max_j cos_j^4 · Tanimoto(cand, neighbour_j)`
   over the same 5 leak-free library neighbours), every μ ≥ 0.1 is **negative** on the primary base with
   the CI below 0 (μ 0.1: −0.0024 [−0.0049,−0.0002]; μ 0.5: −0.0099 [−0.0155,−0.0051]; μ 1.0: −0.0182
   [−0.0258,−0.0112]). μ 0.05 is −0.0006 [−0.0024,+0.0010]. Restricting the reorder to ranks 2-5 shifts the
   deltas by at most 0.004 and never changes a sign. On `fused_rank` the best analogue arm is μ 0.05 at
   **+0.0024** [−0.0007,+0.0058] (board **+0.0009**) — 9× below the +0.008 tie bar, CI straddles 0.
3. **Best case on either base: +0.0028 MRR = +0.0010 board**, against a tie threshold of 0.008 and the
   +0.015 bar. Nothing here is worth a byte on the Kaggle clock. **No patch is built.**
4. Why: the order the cell consumes is already strong (top-1 **55.5 %**, MRR **0.742**) and the analogue
   score used alone is *worse than that order* (truth top-1 **40.5 %**, MRR 0.560 vs base 0.758 on the same
   molecules). The channel does carry structure signal (truth A mean 0.286 vs rivals' 0.147; truth is the
   analogue argmax in 40.5 % of molecules) — it is simply not better than the frozen fusion order it would
   be added to. Analogue voting paid **in the deep PubChem tier** (`analog.md`, +0.0775, median rank 622 → 4);
   it does not pay on the curated 25.

---

## 1. Instrument: which list, which shards, what is leak-free

`work/out_v66-sim{0..5}` is the real 0.51x pipeline with `SIM_DETRAIN=1`. Only shards **0-2** have test
spectra on this disk (`work/msgpt/sim{k}_test.parquet`; shards 3-5 have none), so the N-1c cell and any
spectra-based analogue channel are no-ops on shards 3-5. Shards 0-2 hold **348 molecules**, and **338** of
them yield a usable `[M+H]+`/`[M-H]-` spectrum in `build_spectra` (the other 10 have no spectrum, hence no
graph or library evidence); the rank prior still applies to every list, so all but two stay in the tables —
**346 molecules**. The two dropped
(`m_s6c589`, `m_sf133d`) have their truth pushed outside the 25 slots by the fusion, i.e. they are absent;
no rank-only arm can touch them (including them as 0 leaves every delta unchanged and lowers the absolute
MRR by 0.004).

The v66 SIM notebooks contain **no N-1c cell** (grep over all 36 cells of `casmi26-v66-sim{0,1}`: no
`_NNET`, `n035net`, `rerank_net`, `build_graph`, `library_raw_edges`). So `final_rank` is *not* the cell's
own output — it is the ICEBERG/GLACIER order the cell consumes at inference. That makes it the primary base:

| base | what it is | MRR@25 | top-1 | rank 1 / 2-5 / 6-25 | mass ranks 2-25 |
|---|---|---|---|---|---|
| `final_rank` (**primary**) | the submitted list the cell reranks | 0.7416 | 0.5549 | 192 / 143 / 11 | 0.183 |
| `fused_rank` (secondary) | pre-ICE/GL (strongbase.md's strong base) | 0.5475 | 0.2457 | 85 / 256 / 5 | 0.297 |
| hidden board (budget.md) | post-cell submission | 0.481 | 0.440 | 44 % / 8.5 % / 3.3 % | 0.041 |

The SIM's reorderable mass at ranks 2-25 is **4.5-7× the board's**, and it has **0.6 % absent** (346/348
have the truth in the 25 slots). Whatever a rank-2-5 arm gains on SIM is therefore an *optimistic* reading;
a null here is conservative.

**Library and leak rule.** The library is the shipped consensus library (`train_full.npz`: **243,924**
`[M+H]+` + **98,447** `[M-H]-` entries, **261,867** structures — exactly the `analog_deployed.py` counts).
**694/694** SIM truth keys occur in `data/train.parquet`, i.e. every simulated query's own spectrum *is* in
the library. Exclusion is by the competition metric key: **the whole shard's truth-key set (117-119 keys) is
removed from every query's neighbour search**, not just the query's own key — the hidden test is absent from
the library, and a real query never sees another test molecule's spectrum either. Audit
(`an_main_leakcheck.py`): **0 self edges and 0 cross-truth edges** across all 310 queries. A second audit
(`an_main_leakcheck2.py`) rules out an identity under another key: the maximum Tanimoto between the truth and
any kept neighbour structure is **0.975** (1/310 queries ≥ 0.95, median 0.593) — the neighbours are analogues,
not the answer.

**Retrieval** is the notebook's own code path (`build_spectra`, `library_raw_edges` τ 0.6 / top-100 prefilter
/ ≥6 matches / exact modified cosine, `select_library_edges` k=5). Because the library is large, it is run in
three 100 k-entry slices; the per-slice top-100 union is a superset of the global top-100, and the final
k=5 is chosen on the exact cosine, so this is lossless in the direction that matters.

Coverage and quality on the 346 molecules:

| quantity | value |
|---|---|
| molecules with ≥1 library neighbour | 309 (89.3 %) |
| molecules with 5 neighbours | 275 |
| top-1 neighbour cosine (median, q10-q90) | 0.847 (0.693-0.955) |
| molecules with a **test-test** graph edge | **28 / 346** (6/6/8 edges in shards 0/1/2) |
| real test set, same graph rule (`series_test_graph.json`) | 114 / 391 (29.2 %) |

The SIM's test-test graph is **4× sparser than the real hidden set's**, so this bench exercises the library
half of N-1c and barely exercises the graph half: the SIM cannot rule out a graph-driven effect on the hidden
set, it simply does not exercise it (and a sparse graph is one reason the shipped cell's value is small here).

## 2. The λ arms

Applied exactly as shipped: arm D (lib + mass), two steps at the arm's own λ (step 1 produces the list that
step 2 reads), rank-1 lock against the graph-only step-1 order at the same λ; `z(-log rank) + λ·z(N)`.
Reference = λ 0.35. CI = 95 % paired bootstrap over molecules (4,000 draws).

| arm | MRR | Δ vs λ 0.35 | board Δ | top-1 | top-5 |
|---|---|---|---|---|---|
| **primary `final_rank`** | | | | | |
| λ 0.35 (shipped) | 0.7438 | — | — | 0.552 | 0.977 |
| λ 0.2 | 0.7428 | −0.0010 [−0.0049,+0.0035] | −0.0004 | 0.555 | 0.977 |
| λ 0.25 | 0.7440 | +0.0002 [−0.0029,+0.0043] | +0.0001 | 0.555 | 0.977 |
| λ 0.45 | 0.7418 | −0.0020 [−0.0046,+0.0006] | −0.0007 | 0.552 | 0.977 |
| λ 0.5 | 0.7391 | **−0.0047 [−0.0092,−0.0010]** | −0.0017 | 0.549 | 0.977 |
| λ 0.75 | 0.7370 | −0.0068 [−0.0142,+0.0005] | −0.0024 | 0.552 | 0.977 |
| λ 1.0 | 0.7305 | **−0.0132 [−0.0216,−0.0054]** | −0.0047 | 0.546 | 0.971 |
| **secondary `fused_rank`** | | | | | |
| λ 0.35 (shipped) | 0.5709 | — | — | 0.249 | 0.977 |
| λ 0.2 | 0.5627 | **−0.0082 [−0.0142,−0.0024]** | −0.0029 | 0.246 | 0.983 |
| λ 0.25 | 0.5671 | −0.0038 [−0.0082,+0.0006] | −0.0013 | 0.249 | 0.983 |
| λ 0.45 | 0.5729 | +0.0020 [−0.0020,+0.0062] | +0.0007 | 0.249 | 0.977 |
| λ 0.5 | 0.5737 | +0.0028 [−0.0018,+0.0076] | +0.0010 | 0.249 | 0.977 |
| λ 0.75 | 0.5680 | −0.0029 [−0.0105,+0.0050] | −0.0010 | 0.249 | 0.968 |
| λ 1.0 | 0.5588 | **−0.0121 [−0.0222,−0.0018]** | −0.0043 | 0.240 | 0.962 |

λ 0.25 and λ 0.35 are **tied at the top of the primary grid** (+0.0002, far inside the CI); the point
estimate falls monotonically above 0.35, with the CIs at 0.5 and 1.0 below 0. On the secondary base 0.5 is
nominally best by +0.0028 (CI straddles), and 0.2 and 1.0 are significantly negative. The shipped value sits
at the optimum of the only list the cell actually sees — no arm gives a positive CI there. This is
independent corroboration of `analog_audit.md` §4 (`work/n1c` public-data replay:
np −0.0004 [−0.0017,+0.0010], tims +0.0007 [−0.0027,+0.0044], every τ/λ/top-k variant inside ±0.008):
the cell is inert on the main list on two different benches, and on this one higher λ is worse.

The shipped cell's own value on that list: **+0.0022** MRR [−0.0026,+0.0065] (board +0.0008), while it
**changes 308/346 lists** — almost pure churn once the ICE/GL order has already placed the truth. On the
pre-fusion base it is +0.0234 [+0.0154,+0.0314] (board +0.0083) — the number a pre-fusion bench shows — but
the cell never sees that list.

## 3. The deployed analogue score as an extra term

`A(candidate) = max_j cos_j^4 · Tanimoto(candidate, structure_j)` over the k=5 leak-free neighbours (the
shipped `analog.md` retrieval, `cos^4` — `analog_deployed_w4`). Merge: `z(-log rank) + 0.35·z(N) + μ·z(A)`;
"full" reorders 1-25, "2-5" reorders only the four candidates at ranks 2-5 of the shipped cell and leaves
rank 1 and ranks 6-25 untouched.

| arm | MRR | Δ vs shipped | board Δ | top-5 |
|---|---|---|---|---|
| **primary `final_rank`** (base 0.7416) | | | | |
| λ .35 + 0.05·A (full; 2-5 same to 2 dp) | 0.7432 | −0.0006 [−0.0024,+0.0010] | −0.0002 | 0.977 |
| λ .35 + 0.1·A (full) | 0.7414 | **−0.0024 [−0.0049,−0.0002]** | −0.0008 | 0.977 |
| λ .35 + 0.1·A (2-5) | 0.7413 | **−0.0025 [−0.0050,−0.0002]** | −0.0009 | 0.977 |
| λ .35 + 0.15·A (2-5) | 0.7410 | **−0.0028 [−0.0054,−0.0003]** | −0.0010 | 0.977 |
| λ .35 + 0.25·A (2-5) | 0.7388 | **−0.0050 [−0.0090,−0.0013]** | −0.0018 | 0.977 |
| λ .35 + 0.5·A (2-5) | 0.7340 | **−0.0098 [−0.0151,−0.0050]** | −0.0035 | 0.977 |
| λ .35 + 1.0·A (2-5) | 0.7292 | **−0.0146 [−0.0212,−0.0087]** | −0.0052 | 0.977 |
| A only, μ 0.25 (2-5) | 0.7416 | −0.0022 [−0.0046,−0.0002] | −0.0008 | 0.977 |
| **secondary `fused_rank`** (base 0.5475) | | | | |
| λ .35 + 0.05·A (full = 2-5) | 0.5733 | +0.0024 [−0.0007,+0.0058] | +0.0009 | 0.977 |
| λ .35 + 0.1·A (2-5) | 0.5726 | +0.0018 [−0.0018,+0.0056] | +0.0006 | 0.977 |
| λ .35 + 0.15·A (2-5) | 0.5731 | +0.0023 [−0.0019,+0.0065] | +0.0008 | 0.977 |
| λ .35 + 0.25·A (2-5) | 0.5708 | −0.0000 [−0.0052,+0.0051] | −0.0000 | 0.977 |
| λ .35 + 0.5·A (2-5) | 0.5666 | −0.0043 [−0.0108,+0.0021] | −0.0015 | 0.977 |
| λ .35 + 1.0·A (2-5) | 0.5601 | **−0.0108 [−0.0190,−0.0029]** | −0.0038 | 0.977 |

Only the primary base is a valid test of "extra term on the submission"; there the analogue term is
**negative from μ = 0.1 up**, and its best point (−0.0006 at μ 0.05) is a 0.0002 board loss. On the
pre-fusion base it is indistinguishable from zero at small μ and strongly negative at large μ. There is no
μ at which the CI's lower bound clears 0 on either base.

## 4. Why the analogue channel cannot help this list

| quantity (346 molecules; 309 with a library neighbour) | value |
|---|---|
| base order, MRR on the 309 | 0.7583 |
| analogue score alone (no rank prior), MRR | 0.5597 |
| analogue score alone, truth top-1 / top-3 / top-5 | 0.405 / 0.628 / 0.741 |
| N-1c score alone, MRR | 0.6121 |
| N-1c score alone, truth top-1 / top-3 / top-5 | 0.476 / 0.673 / 0.783 |
| truth analogue A (mean / median) vs rivals' median A | 0.286 / 0.261 vs 0.147 |
| truth is the analogue argmax | 0.405 |
| ceiling: every truth at ranks 2-5 moved to rank 1 | +0.2190 MRR (board **+0.0777**) |

The analogue channel is real — truth A is ~2× the rivals' median and it alone recovers top-1 for 40.5 % of
molecules. But the base order already has the truth at rank 1 for 55.5 %, and the headroom that is left
(+0.078 board if *all* ranks 2-5 were fixed) is not reachable by this score: mixing a 0.56-MRR ranking into
a 0.76-MRR one with any weight either does nothing (μ→0) or destroys the good order (μ up). The same is true
of the N score (0.61 alone) — which is exactly why the shipped cell churns 308 lists for +0.002.

## 5. Reproduce

| script | output | wall |
|---|---|---|
| `analysis/deepseek/an_main_prep.py --shards 0,1,2` | `analysis/deepseek/work/anmain/sim{k}_prep.json` | 89 / 80 / 95 s |
| `analysis/deepseek/an_main_bench.py --base both` | `analysis/deepseek/work/anmain/an_main_bench.json` | 51 s (byte-identical on rerun) |
| `analysis/deepseek/an_main_diag.py` | `analysis/deepseek/work/anmain/an_main_diag.parquet` | ~30 s |
| `analysis/deepseek/an_main_leakcheck.py` | 0 self / 0 cross-truth edges | <1 s |
| `analysis/deepseek/an_main_leakcheck2.py` | max truth-vs-neighbour Tanimoto 0.975 | ~15 s |
| `analysis/deepseek/an_main_verify.py` | 0 table↔JSON mismatches | <1 s |
| `analysis/deepseek/an_main_basecheck.py` | shipped-vs-base +0.0022 / +0.0234 | <1 s |

Single process, ~2 GB peak (library npz + three 100 k slices); the machine was shared with unrelated jobs
throughout. Bootstrap seed 17, 4,000 paired draws over molecules. Board conversion `0.4 × 796/897 = 0.355`
per MRR point (`budget.md`); deltas below 0.008 are ties (SE 0.016).

## 6. What this does not measure, and what is left

- **The graph half of N-1c is nearly untested here**: 28/346 SIM molecules have a test-test neighbour
  (6-8 edges/shard) versus 114/391 on the real test. The library half carries the cell on the SIM. A graph
  effect on the hidden set would not show up on this instrument — but the board's own λ record (λ ≥ 0.5
  negative) and the `work/n1c` main-list replay agree with the null, so this is a limitation, not a live
  opening.
- **The SIM has almost no absent bucket** (2/348 = 0.6 % vs 38.8 % on the board) and 4.5× the board's
  reorderable mass at ranks 2-25. A reorder-only arm can only look *better* here than on the board; it still
  gained nothing.
- **`ICE_MAX_MOLS=0`** in the SIM: ICE scores are on 1.4 % of rows, so no ICE-weight or ICE×N interaction is
  testable.
- The analogue channel's measured value is where `analog.md` put it: **adding candidates in the deep
  PubChem tier** (+0.0775 with the deployed retrieval), not reordering an already-curated 25. Nothing in
  this report changes that; nothing here is worth spending the submission clock on.
