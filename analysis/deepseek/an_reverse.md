# AN-REVERSE — do a candidate's own analogues vouch for it?

## Verdict

**NO-GO.** Asking a candidate's structural neighbourhood to vouch for it is a real but *sparse* signal. On the warm
deployed lists the pre-registered rule (swap ranks 1↔2 when the Tanimoto-weighted reverse score favours rank 2 by more
than 0.05) can only be evaluated on **33 of 89 queries** — the rest have no analogue of rank 1 or rank 2 at Tanimoto
≥ 0.6. On those 33 it fires **7** times, fixes **5**, breaks **2**, and moves rank-1 Tanimoto by **+0.0101** (95 % CI
**−0.0047 … +0.0304**, p(Δ≤0) **0.117**). Diluted over all 89 listed queries (56 of which it cannot judge) the effect is
**+0.0038** (CI **−0.0016 … +0.0113**). Cold it never fires at all: **0 swaps**, and only **1** judgeable rank-1/2 pair in
68 queries.

The blocker is coverage, not the idea. In a 261 k-structure library only **54 %** of the warm rank-1 candidates have even
one analogue at Morgan Tanimoto ≥ 0.6 (median **1** analogue); cold, with the enveda rows removed, coverage falls to
**24 %** (median **0**). For half the candidates the reverse view has nothing to say, and where it does the vote is worth
a hundredth of a Tanimoto point. No notebook change is proposed.

The weak positive is honest and narrow: when the reverse score *does* disagree with the deployed order **and** the direct
`modcos` gap is small (≤ 0.05), it went **4 fixes / 0 breaks** and +0.0053 rank-1 Tanimoto. That is a post-hoc slice of
four queries, not a shippable rule; it is recorded for a future job, not used here.

## 1. What was measured

The other side of the retrieval question. Instead of "which candidate matches the query spectrum", each candidate is
asked: **do the spectra of your own close analogues match the query?**

**Bench.** The deployed neighbour lists on the 100-molecule `big_depth` bench, warm and cold exactly as in `an_cold.md`:
warm `analog_deployed_neighbors.parquet` (**426 anchors / 89 queries**, ranks 1-5), cold `an_cold_enveda_neighbors.parquet`
(**226 / 68**). Each row carries the candidate structure (`smiles`, `libkey`), its rank (`prank`) and the deployed score
(`modcos`). Query spectra are the same consensus spectra the paired AN-* jobs used (`build_spectra` over
`big_depth_tims_spectra.parquet`).

**Endpoint.** Structural Tanimoto of the rank-1 candidate to the query's **truth structure** (the query's own
InChIKey-14, located in the PubChem window the frozen bench uses: `analog_bench._window` over
`ext/ahmedberatozer__casmi26-pubchem-tier`), plus fix:break counts of the swap and hit@1 at Tanimoto ≥ 0.6.

**Why not mrr5.** The analog bench scores candidates with a `modcos**4`-weighted vote over the five anchors
(`an_pair_bench.py` L150-158); permuting which anchor is "rank 1" leaves every candidate score bit-identical, so the
swap is a mathematical no-op on that metric. Reporting an mrr5 delta here would be a fabricated measurement. The
instruments where rank *is* the metric cannot be scored offline: the v66 SIM spectra exist only inside the Kaggle run
(`strongbase.md` §2), and the hardbench candidate lists are not in this workspace. So the real list is scored on the one
quantity this bench does provide: is the candidate at rank 1 structurally closer to the truth after the swap?

## 2. The reverse score

For candidate `C` at rank `r`:

1. **Analogue set** — library structures with Morgan (radius 2, 2048, stereo-stripped) Tanimoto **≥ 0.6** to `C`,
   capped at the **20 closest**, excluding `C` itself, the query's own InChIKey-14 and its `sanpier` key.
2. **Vouch** — for each analogue, the deployed `modified_cosine(query spectrum, analogue spectrum)` in the candidate's
   adduct, i.e. the same precursor-shift match the retriever already makes.
3. **Aggregate** — `rev_w = Σ(T·cos) / ΣT`, Tanimoto-weighted.
4. **Swap rule** — swap ranks 1 and 2 only when `rev_w(2) − rev_w(1) > 0.05`. Margin fixed before the run.

Design choices, against `ANTIALGORITHM.md`. The default here is "plain mean over all analogues, tune the margin on the
bench, re-sort all five". Each was rejected for a fact about this project:

* **Mean → Tanimoto-weighted.** The library's own label distribution is dominated by weak neighbours (q90 Tanimoto 0.43,
  `an_pair.md`), so a neighbourhood sitting at exactly 0.6 is mostly noise; the closest members are the only voters whose
  spectrum should mirror the candidate's.
* **Tuned margin → fixed 0.05, with the sweep printed as sensitivity only.** A margin chosen on 33 judgeable queries
  would be fit to noise; the sweep below shows the result is flat in it anyway.
* **Re-sort all five → swap 1↔2 only.** The deployed order is already good (rank-1 Tanimoto 0.412 vs rank-2 0.369);
  always swapping is catastrophic (−0.049, 35 fixes / 52 breaks), so the rule must be a rare correction, not a new sort.

## 3. Warm result

`rev_w`, margin 0.05. The rule is defined per query only when both ranks have at least one analogue:

| population | n | rank-1 TT before | after | hit@1 before | after | swaps | fix | break | Δ TT (95 % CI) | p(Δ≤0) |
|---|---|---|---|---|---|---|---|---|---|---|
| judgeable rank-1/2 pairs | **33** | 0.4706 | **0.4807** | 0.273 | 0.303 | 7 | 5 | 2 | **+0.0101** (−0.0047 … +0.0304) | 0.117 |
| diluted over all listed queries | 89 | 0.4123 | 0.4161 | — | — | 7 | 5 | 2 | +0.0038 (−0.0016 … +0.0113) | 0.110 |

The judgeable population is better-covered and therefore stronger at rank 1 (0.4706 vs 0.4123 over all); the rule moves
it by a hundredth of a Tanimoto point, with a CI that crosses zero.

Margin sensitivity, diluted across all queries exactly as in `an_reverse_diag.py` (so the 0.05 row reads the diluted
+0.0038 rather than the 33-query +0.0101):

| margin | swaps | fix | break | Δ TT |
|---|---|---|---|---|
| 0.02 | 10 | 7 | 3 | +0.0053 |
| **0.05 (pre-registered)** | **7** | **5** | **2** | **+0.0038** |
| 0.10 | 5 | 4 | 1 | +0.0043 |
| 0.15 | 4 | 3 | 1 | +0.0034 |

Aggregator sensitivity: `rev_mean` gives 7 / 5 / 2, +0.0038; `rev_t3` gives 8 / 6 / 2, +0.0039; `rev_max` is the only
loser (5 / 2 / 3, −0.0045). The signal is in the neighbourhood average, not in its single best member. Tanimoto weighting
and the plain mean land on the same swaps and the same ΔTT here — the weighting was a reasoned default-escape but it is
not load-bearing on this bench.

Where the rule fires it is not random: over the rank-1/2 pairs the correlation between `Δrev` and `ΔTT` is **+0.123**
(n = 33), and within a query the reverse score ranks the five candidates in the same order as their Tanimoto at median
Spearman **+0.20** (n = 51 queries with ≥ 3 informative candidates). But it only crosses the 0.05 margin on 21 % of the
pairs it could judge.

## 4. Cold result

Same lists, retrieval library with every `enveda-180` row removed (`an_cold.md`), same rule:

| | rank-1 TT | hit@1 (TT ≥ 0.6) | swaps | fix | break |
|---|---|---|---|---|---|
| deployed order | **0.2603** | 0.044 | — | — | — |
| after reverse swap | 0.2603 | 0.044 | **0** | 0 | 0 |

Coverage collapses: only **24 %** of cold rank-1 candidates have a single analogue at Tanimoto ≥ 0.6 (median 0), against
54 % warm, and only **1 of 68** queries has both rank 1 and rank 2 covered. The 87 k cold library simply does not contain
the neighbourhoods. Within the ten queries that do have ≥ 3 candidates with at least one analogue, the reverse score
tracks Tanimoto at median Spearman **+0.80**, but a rule that cannot fire is not a rule.

## 5. Why this does not ship

* **Coverage is the ceiling.** Median analogue count is 1 warm, 0 cold; only 33 of 89 warm queries and 1 of 68 cold ones
  can be judged at all. A score that is undefined for most candidates cannot be a rank-1 tie-breaker; it would need a
  much denser analogue library or a lower Tanimoto floor, and the floor is what makes the voters trustworthy.
* **The effect size is below the bench's resolution.** +0.0101 rank-1 Tanimoto on the 33 queries it can judge (+0.0038
  diluted over all 89), both CIs crossing zero, p ≈ 0.11, on a metric whose own oracle gap is 0.199 (`an_pair.md` §3).
  Even the optimistic margin (0.02) buys +0.005 diluted.
* **Rank order is already right.** Always swapping is −0.049 with 35 fixes / 52 breaks; the deployed `modcos` order is a
  better structural ranker than the reverse view overall. Only the rare disagreement is informative.
* **The one clean slice is too small to trust.** Restricting to a direct `modcos` gap ≤ 0.05 gives 4 swaps, all fixes,
  but that is four queries and a gate chosen after seeing the fix/break asymmetry.

## 6. Cost

* Warm, single process: **507 s** — library build 300 s, 261 k Morgan fingerprints 84 s, analogue search + **701**
  `modified_cosine` calls on 426 candidates 122 s (≈ 0.29 s per candidate, ≈ 1.4 s per query for five).
* Cold: **86 s** — library 43 s, fingerprints 25 s, scoring 18 s (305 analogue pairs).
* The fingerprint build is the part that would be reused across queries; per-query analogue search is cheap once the
  library matrix exists (≈ 0.1 s per candidate).

## 7. Leak-free statement

* The query's own InChIKey-14 and its `sanpier` key are excluded from every analogue set; a candidate is excluded from
  its own neighbourhood.
* The truth structure is read only to score the swapped list (Tanimoto), never inside the reverse score or the rule.
* No fitting on the 100 bench molecules: the aggregator, the 0.6 floor, the 20-analogue cap and the 0.05 margin were
  fixed before the run; the margin/aggregator tables are sensitivity, not selection.
* No web, no Kaggle, no submission, no push; everything new is under `analysis/deepseek/`.

## 8. Reproduction

```bat
py -3.14 -X utf8 analysis\deepseek\an_reverse.py --scenario warm --out an_reverse_warm.json
py -3.14 -X utf8 analysis\deepseek\an_reverse.py --scenario cold --out an_reverse_cold.json
py -3.14 -X utf8 analysis\deepseek\an_reverse_diag.py
py -3.14 -X utf8 analysis\deepseek\work\an_reverse_extra.py
py -3.14 -X utf8 analysis\deepseek\work\an_reverse_pairs2.py
```

## 9. Files

- `analysis/deepseek/an_reverse.py` — analogue search, reverse score, swap evaluation, sensitivity.
- `analysis/deepseek/an_reverse_diag.py` — margin/gap sweep, paired bootstrap over all queries, always-swap control.
- `analysis/deepseek/work/an_reverse_extra.py` — coverage and hit@1 before/after.
- `analysis/deepseek/work/an_reverse_pairs.py`, `an_reverse_pairs2.py` — the 33-query judgeable population, its paired
  bootstrap and the cold judgeable count.
- `analysis/deepseek/work/an_reverse_warm.parquet` / `.json` — 426 candidates, per-candidate `rev_*`, `tt`.
- `analysis/deepseek/work/an_reverse_cold.parquet` / `.json` — 226 candidates.
- This file. Nothing committed or pushed.
