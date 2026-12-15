# IDEAS2 — six untried kinds; the best one measured and killed

**Verdict.** The corpus positional prior is real but small and aimed at the wrong population: leak-free held-out
MRR@25 **+0.013** (CI −0.013…+0.041), bought by breaking 4 % of correct rank-1s. NO-GO. It also explains why
library-commonness scores look great offline: the truth is in the corpus **234/234** times, the shipped rank-1 only
**158/234**; removing every judged structure cuts the gain from **+0.040 to +0.013**.

**Seed.** scooter → one molecule's 20/40/60 eV ladder is a short trip between adjacent places; "nobody speaks the same
language" → four generators rank in incomparable scales.

## Defaults rejected

1. **Another rank-1 swap/gate on an existing score.** Every such arm transferred at ~2 %; the board has no library
   relatives to fire on.
2. **Another peak-coverage / isomer scorer.** `big_isomer` showed the physics is capped — the top-25 already explains
   the peaks.
3. **Grow the pool for recall.** 40–45 % of truths are off-list, but pool growth is closed and leaves the counted ranks
   untouched.

## The six

**1. Corpus positional prior** (statistical). Count (ring-system, canonical attachment rank, substituent) triples over
94 k natural products; score a candidate by mean log frequency of its atom environments. Transfers because it is
per-candidate and independent of the fused rank — new information, not a re-weighting.
Test: 234 judge pairs, clean vs contaminated counts, md5 halves. **3 h. (RUN — below.)**

**2. Collision-energy agreement** (condition consistency). One fragmentation graph must explain the 20, 40 and 60 eV
ladders; fragments explained at only one energy count against the candidate. Transfers because the board feeds all
three ladders to the same 59-cell bundle, so the term is free at inference. Test: on judge molecules with saved
ladders, cross-energy explained intensity of truth vs rank-1. **4 h.**

**3. Generator provenance** (selection model). Treat each candidate's source set (popularity, library cosine, neural,
engine, deep tier) as a hyperedge and fit P(truth | sources) — models the generator, not the candidate.
Transfers because the board notebook exposes those source columns per slot. Test: 5-fold AUC on the 234 judge rows
using only `src/pc_rank/v_rank/e_rank`. **2 h.**

**4. Library identifiability** (decision theory). Per formula, count how many distinct library structures the ±10 ppm
window admits; a saturated formula cannot be fixed by any reranker, so budget goes to unsaturated ones. Transfers
because it chooses which board molecules to attempt, not which candidate. Test: does per-formula saturation predict
truth-at-rank-1? **2 h.**

**5. Precursor forensics** (orthogonal measurement). Adduct identity and the M+1/M+2 envelope fix charge and the
S/Cl/Br count, deleting candidates the formula window should never have admitted. Transfers because board precursors
carry adduct annotations the pipeline ignores. Test: share of rank-1 impostors violating the isotope-implied heteroatom
count. **3 h.**

**6. Sample co-elution context** (relational). Molecules sharing a run share a matrix and usually a biosynthetic
family; predict the family from the run's other molecules, then prefer candidates inside it. Transfers because board
rows are batched by sample, a grouping no per-molecule rule uses. Test: are same-run truth structures closer than
random pairs on the judge shards? **3 h.**

## Test of idea 1 (run)

Corpus: 95,157 public structures (`enveda-180` excluded), 355 k radius-3 environment bits; the clean rebuild drops
8,446 judged candidates (93,914 left). Prior = mean log1p(df) over a candidate's environments; fused as
z(−final_rank) + w·z(prior), w on the md5 fit half, MRR@25 tie-averaged over 9 tie-breaks.

| counts | w* | held-out MRR@25 | Δ | 95 % CI |
|---|---|---|---|---|
| contaminated | 3.0 | 0.6423 → 0.6822 | +0.040 | −0.009 … +0.089 |
| clean | 0.75 | 0.6423 → 0.6555 | +0.013 | −0.013 … +0.041 |

By population: already-correct (93) **−0.022** (CI −0.043…−0.005); hard rank>1 (141) **+0.037**
(+0.016…+0.061); the audited hard 75 **+0.012** (−0.005…+0.031); non-audited hard (66) **+0.065**. The prior knows
where nature puts a substituent on the *easy* isomers and nothing on the 75 that decide the board. Base-rate trade,
not signal: hard-case flips bought by breaking correct rank-1s. Kill it.

**What survives.** The leak audit: corpus-derived features must be rebuilt with all judged structures removed, or they
score the truth's membership, not the chemistry. Code: `analysis/deepseek/ideas2/dsr/prior_*.py`; ideas 3 and 5 are next.
