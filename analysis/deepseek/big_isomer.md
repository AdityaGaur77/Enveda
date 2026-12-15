# Big idea B — can physics separate same-formula isomers at rank 1?

**Verdict: No. The channel is capped and the physics in it is already inside the leader.**

Three untrained, non-neural physics scores were built and measured on the leak-free isomer bench
(1,461 molecules, truth + 30 documentation-ranked same-formula rivals). None beats the fused
`documentation prior + fragment coverage` leader by more than **+0.0046 MRR**, and every one of them
*overrides* the leader at a **loss** at every firing margin (best −0.0010, worst −0.0356). The whole
ranks 2–25 channel is worth only **+0.037 of the 0.511 score**; a perfect isomer discriminator is
therefore worth +0.02 to +0.04 — only 1.3× to 2.7× the +0.015 target — and the best measured conversion
is 2.7 % of the bench's promotion ceiling. This agrees with the one field test that exists:
the shipped MetFrag-lite overlay scored **0.470 (−0.003)**.

All bench numbers below are **leak-free by construction**: `work/isobench/bench.json` builds each
molecule from its true structure plus up to 30 *same-formula* PubChem rivals ordered by documentation
counts (SID/PMID), and nothing in `iso_prop.py` / `iso_multispec.py` / `iso_crossmode.py` is trained.
No hidden-test or LB information enters any score.

---

## 0. Column audit — what the hidden test has that the 0.511 code never reads

`data/test.parquet` (1,213 rows / 400 molecules) carries exactly these 12 columns, with the number of
mentions in the shipped notebook's 913 kB of code:

| column | notebook mentions | used how |
|---|---|---|
| `molecule_id` | 191 | joins, dedup, network |
| `spectrum_id` | 2 | view only |
| `ms2_mzs` | 20 | all spectrum matching |
| `ms2_normalized_intensities` | 18 | all spectrum matching |
| `adduct` | 164 | candidate generation, ExtLib, network |
| `ionization_mode` | 16 | adduct/mass logic |
| `precursor_mz` | 31 | candidate generation, formula window |
| `collision_energy_ev` | 6 | **one scalar feature** into the neural scorer (`ce = mean(ce_arr)`) |
| `base_peak_intensity` | **0** | never read |
| `instrument_type` | **0** | never read (constant: `timsTOF`) |
| `collision_energy_orig` | **0** | never read |
| `collision_energy_orig_units` | **0** | never read (constant: `eV`) |

Two consequences, both fatal to the task's first suggestions:

1. **No ion-mobility, CCS, drift-time, retention or scan-order column exists** in `test.parquet` *or*
   `train.parquet` (searched `ccs|drift|mobility|retention|rt|rrt|scan`: zero hits), even though the
   instrument is a timsTOF that measures CCS natively. The export dropped it. **CCS / RT ideas are
   dead at the source, not on the merits** — there is nothing to score.
2. Every remaining unused column (`base_peak_intensity`, `instrument_type`, CE fields) is **constant
   across the candidates of one molecule**. A same-formula tie can only be broken by a quantity that
   *differs between candidates* while being predicted from the peak list. The only such channel in the
   file is `(ms2_mzs, ms2_normalized_intensities)` — which the neural scorer and `frag_def` already
   consume. So the search space for "new physics" is exactly: a *different way to use the same peaks*.

The acquisition structure is also the one the ideas below exploit: 345/400 molecules have ≥2 spectra,
297 have ≥2 single-CE spectra, 97 have both polarities, 108 have >1 adduct, and **298 rows are merged
20+40+60 eV peak lists** (collapsed to `ce=40` by the neural feature). Median 230 peaks/row, 1,052 rows
with ≥50 peaks.

---

## 1. How much is left in ranks 2–5 at all

The task brief's decomposition does not add up, and the correction matters: 0.440 + 0.037 + 0.001 =
0.478, not 0.511. The LB-consistent split is **rank 1 ≈ 0.473, ranks 2–5 = 0.037, ranks 6–25 ≈ 0.001**
(HANDOFF line 2271 independently derives rank-1 share ≈ 0.471 from the same 0.038 tail).

That fixes the ceiling of *any* within-list isomer reranker. With tail mass `Σ_{r=2..25} P(r)/r = 0.037`,
promoting every residual truth to rank 1 wins `Σ P(r) − 0.037`, which is largest (+0.038) only if
every single residual truth sits at rank 2, and ≈ +0.02 with any realistic spread across ranks 2–5.
So **a perfect isomer oracle is worth about +0.02 to +0.04 on the LB, not +0.07**, and 40–45 % of
truths are not in the list at all and cannot be helped by any ranker.

The bench shows what the same decomposition looks like when every rival is present (its truth is
absent for only 6.6 %, so it is an optimistic world):

| band (pop+metfrag leader) | molecules | mass (Σ1/r) |
|---|---|---|
| rank 1 | 44.3 % | 0.4428 |
| rank 2 | 13.3 % | 0.0664 |
| ranks 3–5 | 14.2 % | 0.0397 |
| ranks 6–10 | 9.5 % | 0.0130 |
| ranks 11–25 | 12.2 % | 0.0078 |
| >25 | 6.6 % | 0.0022 |

Bench band mass for ranks 2–5 = 0.106, versus 0.037 on the hidden test ⇒ **bench MRR gains overstate
hidden-score gains by ~2.9×**. That conversion is applied to every result below.

---

## 2. Idea 1 — the fragment score must be *precision-aware*, not coverage-only

**Mechanism.** `frag_def` / MetFrag-lite scores a candidate by the intensity of observed peaks it can
explain (recall). It never asks how much *predicted* intensity the candidate promises that is **not
observed** (precision), so a large flexible isomer that can explain almost any peak gets a free pass.
Score `prop` = F1 of (observed-intensity coverage) and (predicted-intensity coverage), where each
1- and 2-bond cleavage carries a *chemical facility* weight from its local environment (amide/ester
C–X = 1.0, other C–heteroatom = 0.9, benzylic/allylic = 0.8, sp3–sp3 = 0.4, ring = 0.08,
multiple bond = 0.05). Positional isomers share fragment *masses* but not cleavage *facilities*, so
they separate. A second variant, `metfrag_cap`, simply normalises coverage by
`log1p(#distinct predicted fragments)` — a capacity prior against "explains everything" candidates.

**Upper bound (oracle, leak-free).** Perfect ranking of the existing list: +0.0664 bench MRR from
rank 2 alone, +0.1684 for ranks 2–5 (= the entire bench band); hidden equivalent +0.038 absolute.

**Realistic gain (measured, leak-free).** `iso_prop.py`, 1,461 molecules, 207 s:

| scorer | top1 | top5 | MRR | ΔMRR vs pop+metfrag |
|---|---|---|---|---|
| `pop` (doc prior) | 0.402 | 0.639 | 0.5139 | −0.0580 [−0.0699, −0.0463] |
| `metfrag` (shipped channel) | 0.232 | 0.531 | 0.3781 | −0.1938 |
| `prop` (new) | 0.228 | 0.473 | 0.3545 | −0.2174 |
| `pop+metfrag` (leader) | 0.443 | 0.717 | 0.5719 | — |
| `pop+prop` | 0.428 | 0.708 | 0.5589 | −0.0130 [−0.0209, −0.0047] |
| `pop+metfrag+0.5·prop` | 0.444 | 0.728 | 0.5750 | **+0.0031** [−0.0038, +0.0100] |
| `pop+metfrag_cap` | 0.450 | 0.722 | 0.5765 | **+0.0046** [+0.0004, +0.0088] |

`prop` is *worse than the coverage score it extends*, and blended in it adds nothing (+0.0031, CI
crosses 0). Capacity normalisation is the only arm with a CI above 0, and it is worth **+0.0046 bench ≈
+0.0016 hidden-equivalent** — below the +0.004 "one molecule" noise floor. The margin gate is worse:
against the fused leader (top1 0.443) a pure-physics override at any margin is **negative**
(metfrag: −0.0154 at 1.0 σ, −0.0027 at 2.0 σ; prop: −0.0017 and `cap`: −0.0010 at 2.0 σ).

**Why it differs from what failed.** It is not a neural re-ranker, not a knob, and not another
coverage variant: it adds a *precision* term (predicted-but-absent intensity) and a connectivity-derived
intensity model, neither of which MetFrag-lite has. But it still uses the same peaks that the trained
spectrum model already reads, which is why it cannot move a leader that contains that information.

**Cheap GO/NO-GO (done).** `iso_prop.py` → **NO-GO** (+0.0016 hidden-equivalent; negative gate).

---

## 3. Idea 2 — require *every* acquisition of the molecule to be explained (conjunction, not mean)

**Mechanism.** The pipeline averages per-spectrum scores (neural mean, MetFrag mean) and never requires
a candidate to explain *all* of a molecule's spectra — yet 345/400 molecules have ≥2 spectra and 97
have both polarities. A wrong isomer usually explains *one* collision energy / polarity well and the
other badly. Aggregate the same coverage evidence with `min` (conjunction) or `mean log` (soft
conjunction) instead of the mean.

**Upper bound (oracle, leak-free).** Identical channel bound: +0.1684 bench, +0.038 hidden.

**Realistic gain (measured, leak-free).** `iso_multispec.py`, same 1,461 molecules, 207 s:

| scorer | bench MRR (all) | MRR (nspec ≥ 2, n=1,055) | top1 |
|---|---|---|---|
| `pop+metfrag` (mean, shipped) | 0.5719 | 0.6195 | 0.443 |
| `pop+cov_min` | 0.5419 | 0.5853 | 0.414 |
| `pop+cov_logsum` | 0.5365 | 0.5835 | 0.412 |

Conjunction **loses −0.0300 / −0.0354** overall and still loses on the very stratum that should favour
it (−0.034 on nspec ≥ 2). Reason: one bad spectrum (low CE, few peaks, or a Na adduct with a different
fragmentation) is usually *noise*, not evidence against the candidate, so `min` mostly multiplies noise.
Even the gate form is weak: `cov_min` overrides the pop leader at +0.0123, but that is against the
*documentation prior*, not the fused leader.

**Why it differs from what failed.** `cespread` tested the *vote* form of "all spectra must agree" and
lost on the LB (0.503). This tests the *scorer* form on a leak-free bench and explains the loss
mechanism: conjunction reduces to min-over-noise, and the per-spectrum scores in the bench are already
highly correlated across a molecule's spectra, so there is nothing left to gate on.

**Cheap GO/NO-GO (done).** `iso_multispec.py` → **NO-GO** (−0.0300 bench ≈ −0.011 hidden).

---

## 4. Idea 3 — cross-mode / cross-adduct **fragment concordance** at rank 1

**Mechanism.** 97 molecules are acquired in both polarities and 108 with more than one adduct; the same
backbone must produce the same *neutral* fragments/losses in both. For each candidate, score the
overlap of the fragment sets explained in mode A and mode B (and across adducts):
`ov = |F_a ∩ F_b| / min(|F_a|,|F_b|)`, plus an intensity-weighted `iov`. This is a per-candidate
structural-consistency requirement, not a per-spectrum match, and the pipeline has nothing like it at
rank 1 (its dual-mode logic only syncs neutral *mass*, and only for ranks 2–25).

**Upper bound (oracle, leak-free).** Same channel bound (+0.038 hidden). On the 352 bench molecules
with a cross-mode/adduct pair, the leader's MRR is 0.5606, so the local ceiling is the same shape.

**Realistic gain (measured, leak-free).** `iso_crossmode.py`, 352/1,461 molecules with ≥1 cross
pair, 119 s:

| scorer | top1 | MRR (cross subset) |
|---|---|---|
| `pop+metfrag` (leader) | 0.440 | 0.5606 |
| `cross_ov` alone | 0.040 | 0.1553 |
| `cross_iov` alone | 0.037 | 0.1541 |
| `pop+metfrag+0.5·ov` | 0.429 | 0.5566 |
| `pop+metfrag+1.0·iov` | 0.412 | 0.5410 |

Standalone the ratio is degenerate (it rewards candidates that explain almost nothing — overlap of two
tiny sets is 1.0), and as a gate it is catastrophic (prec_new 0.00–0.03 vs prec_lead 0.44–0.47,
ΔMRR −0.048 to −0.129). The one real signal is pairwise: `cross_ov` ranks the truth above a
prior-preferred rival **0.636** of the time (vs 0.490 for the leader) — so concordance *does* carry
isomer information, it is just weaker and noisier than what the leader already encodes, and fusion
dilutes it.

**Why it differs from what failed.** Cross-mode fragment *concordance* is not `negmode`, not the
dual-mode neutral-mass sync, and not the `cespread` per-spectrum vote: it is the only idea here that
uses the *relationship between two acquisitions* rather than more of one acquisition. It also survives
a designed fix (require a per-spectrum coverage floor before computing overlap) — but that fix is
exactly idea 2's conjunction, which already measured negative.

**Cheap GO/NO-GO (done).** `iso_crossmode.py` → **NO-GO** for rank 1 (fusion −0.0196, gate −0.048…−0.129
on the 24 % of molecules that have cross pairs).

---

## 5. Why this is structural, not bad luck

1. **The physics is already in the leader.** Fragment-coverage evidence is worth **+0.0580 MRR** over
   the documentation prior alone (0.5139 → 0.5719) and every pure-physics gate against the *raw* prior
   is positive (+0.02). Against the *fused* leader every gate is negative. The deployed leader is a
   spectrum-trained dual-neural ensemble **plus** `frag_def` (the same MetFrag-lite channel), so that
   +0.058 is already banked; there is no second dose.
2. **The field test agrees.** The shipped MetFrag-lite overlay (`frag_rescore.py` + `parallax_physical.py`)
   was run as a pipeline stage and scored **0.470**, i.e. −0.003. That is the same arm as idea 1, on the
   real leaderboard, and it lost by more than the bench predicted.
3. **Only per-candidate predicted quantities can break a tie.** Every unused column is molecule-constant
   (§0); the only varying channel is the peak list, and the two independent ways to read it (trained
   spectrum model, bond-cleavage coverage) are both already in the ensemble.
4. **Rank 1 is frozen downstream.** Cells 25, 22, 24, 27, 29, 31, 33, 35, 37, 39, 40 all protect ranks
   1–2; a new signal can only enter as an appended cell, whose bench analogue is precisely the gate
   analysis — negative at every margin.
5. **The ceiling is the size of one molecule.** Ranks 2–5 carry 0.037 of the score; converting 2.7 % of
   the equivalent bench promotion ceiling (the best measured arm) is +0.0017 hidden. A +0.015 idea would
   have to convert ~40 % of *every* residual rank-1 error, i.e. fix ~4 of the ~6 visible same-formula
   rank-2 errors with no breaks.

---

## 6. What the remaining headroom actually requires

The rank-1 isomer channel is exhausted for untrained physics. The 0.511 → 0.527 gap needs either
(a) an isomer-resolving quantity that is per-candidate predicted, *not* derivable from the peak list
already consumed (none exists in the test columns), or (b) candidate **presence** — the 40–45 % of
truths that are absent, where the fix has to add structures at generation time rather than re-order
them. Every generation-side arm tried so far (wide PubChem pool, generic generators, ExtLib2, formula
variants) lost, so this is a data/coverage problem, not a scoring problem.

---

## 7. Files, commands, and leak status

| file | what it does | leak-free |
|---|---|---|
| `iso_prop.py` | idea 1: intensity-propensity F1 + capacity normalisation, MRR table + margin gate (no training) | yes |
| `iso_prop_analysis.py` | pairwise accuracy on prior-wrong pairs, paired bootstrap, oracle | yes |
| `iso_multispec.py` | idea 2: mean / min / logsum aggregation over the whole acquisition set | yes |
| `iso_crossmode.py` | idea 3: cross-mode / cross-adduct fragment concordance | yes |
| `iso_gate_strong.py` | the decisive test: pure-physics pick vs the *fused* leader at 0.5–2.0 σ | yes |
| `iso_final_numbers.py` (`iso_final_numbers.txt`) | one consistent table (pessimistic ties, 2,000-boot CI) | yes |
| `iso_report_numbers.py` | rank-band decomposition + hidden-transfer discount | yes |
| `iso_col_audit.py` | column audit (test/train schema vs notebook mentions) | n/a |
| `iso_bench_ranks.py` | bench rank profile, test acquisition profile | yes |

Reproduce: `py -3.14 -X utf8 analysis/deepseek/iso_prop.py`, `... iso_multispec.py`,
`... iso_crossmode.py` (≈2–4 min each), then `... iso_gate_strong.py`, `... iso_final_numbers.py`.
Caches: `analysis/deepseek/work/iso_prop_scores.json`, `iso_multispec_scores.json`,
`iso_crossmode_scores.json`, `iso_prop_summary.json`.

**Bottom line:** the untrained physics of same-formula isomer separation is a solved, deployed channel;
three new formulations of it scored +0.0031 / +0.0046 (idea 1), −0.030 / −0.035 (idea 2) and −0.020
(idea 3) against the fused leader on a leak-free bench, and none survives a rank-1 gate. The +0.015
target is not reachable from rank 1 with the columns the hidden test actually ships.
