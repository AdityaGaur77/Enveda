# External-library direct-hit precision per cosine band (extlib2, Stage 7 Source C)

**Verdict: lowering `EXTLIB_TAU` to 0.78 or 0.72 does NOT pay. The good hits are at the top.**
On 3,000 timsTOF query molecules the direct-hit precision is 0.74 at cos ≥ 0.90 but only 0.25 in
`[0.80,0.90)`, 0.11 in `[0.75,0.78)`, 0.00 in `[0.72,0.75)` and 0.01 in `[0.65,0.72)`. With our own rank 1 right
0.44 of the time, only the cos ≥ 0.88 region clears break-even (0.72 at 0.88, 0.44 at 0.78).
Best setting: **`EXTLIB_TAU = 0.85`** (0.88 if you trust the observed library coverage) **plus a 1 %-of-base-peak
floor on both sides of the cosine**, which is the single biggest improvement available here (at TAU 0.88 it lifts
precision 0.721 → 0.780 and MRR gain +0.0040 → +0.0047). A tier-2 band is worth ~nothing at rank 2 (value =
prec × (0.5 − 0.44)); if one is kept it must be `[0.80, 0.88)`, never `[0.72, 0.80)`.

## What was reproduced (step 1)

`analysis/deepseek/extprec.py` copies cell 27 of `kaggle/a511-nist/casmi26-a511-nist.ipynb` verbatim
(`_apex_extlib_overlay`, Source C only — the `extlib2` layout this task names):

| piece | cell 27 lines (extracted cell `_stage7_cell_27.py`) |
|---|---|
| query peaks: `(m>0)&(it>0)&(m<=prec+0.5)`, sorted by mz, `nm = prec − ADDUCT_DELTA[adduct]` | L222–232 |
| reference peaks: `(mz>0)&(it>0)`, drop <3 peaks, sorted by mz; `normalized_smiles`/`ionization_mode`/`precursor_mz` | L353–373 |
| `calc_cosine`: sqrt intensities → L2 → \|Δmz\| ≤ 0.015 Da → greedy one-to-one in descending product order | L390–414 |
| gate: `n_matched >= K_PEAKS (4)`, `MAX_PPM = 15` exact-MW gate vs query neutral mass | L416–422, L461, L465–467 |
| precursor window `tol = prec·10e-6 + 0.002` (strict precursor, `EXTLIB_CROSS_ADDUCT=False`), same-mode only | L451–456 |
| one cosine per molecule = **max over all of its spectra** (`queries[mid]` list) | L442–463 |

So yes: the notebook takes **all spectra of a molecule and keeps the max cosine** (6.3 spectra/molecule here, cap
48 ≥ train max 46). Our `calc_cosine` is byte-equivalent to the cell's (checked on 300 random pairs: 300/300
identical, max |Δ| = 0). Library rows whose `source` contains `NIST` are dropped (3,359 rows, all
`GNPS2:GNPS-NIST14-MATCHES`) → 487,481 rows / 68,416 structures, flat arrays kept index-aligned.
Skipped: the `lib_max >= LIB_TAU (0.90)` short-circuit (L435–437), which needs `frozen_candidate_evidence.parquet`
from the Kaggle working dir. Correctness uses the **scorer** key (parse → `RemoveStereochemistry` →
`TautomerEnumerator` → InChIKey[:14]); Stage 7's `_to_k14` omits the stereo strip, but over all 12,000×3 hits the
two keys differ on 0.1 % of hits, so this changes nothing below.

Queries: `ingest_lib == 'enveda-180'` (timsTOF), 182,941 structures, seeded shuffle (`default_rng(0)`), first
3,000. Truth key = scorer key of the structure's `normalized_smiles`.

## Table 1 — precision per cosine band (step 3, base = exact Stage 7)

n = 3,000 molecules; "hits" already passed K≥4 and the 15 ppm mass gate (238 molecules were mass-rejected).
`truth_in_lib` = share of the band's molecules whose truth is present in extlib2 at all.

| band | n hits | correct | precision | % of queries | truth_in_lib |
|---|---|---|---|---|---|
| [0.90,1] | 35 | 26 | **0.743** | 1.17 | 0.771 |
| [0.80,0.90) | 40 | 10 | **0.250** | 1.33 | 0.250 |
| [0.78,0.80) | 6 | 0 | 0.000 | 0.20 | 0.000 |
| [0.75,0.78) | 18 | 2 | 0.111 | 0.60 | 0.111 |
| [0.72,0.75) | 25 | 0 | 0.000 | 0.83 | 0.000 |
| [0.65,0.72) | 71 | 1 | 0.014 | 2.37 | 0.014 |

Whole sample: **truth in library = 1.40 %** (42/3,000; raw-key check identical: 1.40 %). The 3,000-sample
[0.78,0.80) cell is thin, so the same table on 12,000 molecules (superset of the 3,000; stability only):

| band | n | correct | precision |
|---|---|---|---|
| [0.90,1] | 120 | 82 | 0.683 |
| [0.80,0.90) | 191 | 59 | 0.309 |
| [0.78,0.80) | 49 | 5 | 0.102 |
| [0.75,0.78) | 68 | 3 | 0.044 |
| [0.72,0.75) | 84 | 3 | 0.036 |
| [0.65,0.72) | 277 | 3 | 0.011 |

**Sanpier validation subset** (leak-free): 311 of the 3,000 are in the `split == 'validation'` list and only 2 of
them have their truth in extlib2 (truth_in_lib 0.64 %). In the six bands it holds 21 hits, 2 correct (both at ≥0.75;
3 hits, 1 correct at ≥0.88). On 12,000 molecules: 1,203 val molecules, 11–12 hits at ≥0.88, 6 correct (≈0.50).
Directionally the same, but far too thin to carry the verdict.

## Table 2 — variants (step 4): the 1 % floor separates best

AUC = P(cos of a correct hit > cos of a wrong hit). n = 3,000 (12,000 in brackets).

| variant | AUC | median cos correct / wrong | prec [0.90,1] | prec [0.80,0.90) | ΔMRR at TAU 0.88 |
|---|---|---|---|---|---|
| **base** (Stage 7: sqrt, no floor) | 0.992 (0.993) | 0.915 / 0.401 | 0.743 | 0.250 | +0.0040 (+0.0031) |
| **floor** (peaks < 1 % of base peak dropped, both sides, sqrt) | **0.996** (0.992) | **0.938 / 0.303** | **0.848** | **0.333** | **+0.0047 (+0.0036)** |
| linear (no sqrt) | 0.961 (0.973) | 0.986 / 0.488 | 0.190 | 0.004 | −0.0239 (−0.0239) |

- (a) **1 % floor: better in every band and at every threshold** (at TAU 0.80: 0.617 vs 0.480; at 0.72: 0.444 vs
  0.306; 41 vs 40 correct hits from 303 fewer hits). It is the variant that separates right from wrong best.
- (b) **sqrt is already in Stage 7** (`qa, ra = np.sqrt(qi), np.sqrt(ri)`, L393), so there is no "sqrt variant" to
  add. Removing it (the `linear` row) is catastrophic: it inflates cosines (189 hits at ≥0.90, precision 0.19) and
  makes every threshold negative. Keep the sqrt.

## Table 3 — threshold sweep and expected gain (step 5)

Gain per promoted molecule = precision − 0.44 (our rank-1 accuracy). "MRR all" = gain × promotion share over all
query molecules; the r-columns scale the *coverage* r (see caveat 1) and show how the optimum moves.

base, n = 3,000:

| TAU | n | prec | promo % | gain/promo | MRR all (r=1.4 %) | MRR if r=5 % | if r=10 % |
|---|---|---|---|---|---|---|---|
| 0.92 | 23 | 0.783 | 0.77 | +0.343 | +0.0026 | +0.0113 | +0.0233 |
| 0.90 | 35 | 0.743 | 1.17 | +0.303 | +0.0035 | +0.0160 | +0.0333 |
| **0.88** | 43 | 0.721 | 1.43 | +0.281 | **+0.0040** | +0.0189 | +0.0396 |
| 0.85 | 58 | 0.603 | 1.93 | +0.163 | +0.0032 | +0.0200 | +0.0433 |
| 0.80 (current) | 75 | 0.480 | 2.50 | +0.040 | +0.0010 | +0.0183 | +0.0423 |
| 0.78 (proposed) | 81 | 0.444 | 2.70 | +0.004 | +0.0001 | +0.0174 | +0.0414 |
| 0.75 | 99 | 0.384 | 3.30 | −0.056 | −0.0019 | +0.0164 | +0.0417 |
| 0.72 (proposed) | 124 | 0.306 | 4.13 | −0.134 | −0.0055 | +0.0129 | +0.0390 |

floor variant, n = 3,000: TAU 0.88 → prec 0.780, MRR **+0.0047**; 0.85 → 0.700, +0.0043; 0.80 → 0.617, +0.0035;
0.78 → 0.559, +0.0027; 0.72 → 0.444, +0.0001; 0.65 → 0.303, −0.0060.
On 12,000 molecules the same shape holds and the top is flat: floor 0.90/0.88/0.85/0.80 = +0.0033/+0.0036/+0.0035/+0.0024,
base 0.88/0.85/0.80 = +0.0031/+0.0026/+0.0003.

**Tier-2 (rank-2 hedge, rank 1 untouched).** Its metric value is prec × (0.5 − 0.44), i.e. it only buys the gap
between a rank-2 and a rank-1 answer: 0.80–0.85 → prec 0.20–0.22 → +0.012 per hedge → **+0.0000–0.0001 MRR overall**;
0.72–0.80 → prec 0.09–0.10 → +0.005 per hedge → ≤ +0.0001; 0.65–0.72 → 0.00. The current `EXTLIB_TIER2_TAU = 0.72`
therefore buys nothing; a tier-2 only makes sense as `[0.80, 0.88)` and even that is noise.

## Caveats that decide how much to trust this

1. **The threshold optimum is a function of library coverage, not of the cosine.** Only 1.4 % of our queries have
   their truth in extlib2, so most of the 2,587 hits are decoys (another NP sharing fragments and precursor). Correct
   hits scale with coverage, decoys do not: prec(r) = X·r/r₀ / (X·r/r₀ + Y). At r = 5 % the `[0.80,0.90)` band goes
   from 0.25 to 0.54; at r = 10 % to 0.70 — at which point the optimum moves down to TAU 0.80–0.85
   (+0.018…+0.021 at r = 5 %, +0.042…+0.044 at r = 10 %, table 3). Our query population is the enveda-180
   **screening** deck: only 2 of 12,000 sampled structures are in COCONUT/LOTUS, while the hidden test is natural
   products, which GNPS/MassBank/MSnLib cover far better. If the test coverage is ≥5 %, keep TAU at 0.80–0.82; if it
   is ~1–2 %, raise it to 0.88. **0.85 is the setting within 0.0001–0.001 of the optimum in both worlds** — that is
   the recommendation.
2. **No offline access to our own rank-1 lists**, so "promotion" is approximated by the 0.44 average. Molecules with
   a library spectrum are the well-studied ones where the pipeline is probably already right; those hits are no-ops.
   Every +MRR above is therefore an upper bound (this is the main risk, and it can only be measured on a submission).
3. Stage 7's own config: `ENABLE_EXTLIB2 = False` and `EXTLIB_CROSS_ADDUCT = False` in the scored notebook — the
   0.80/0.72 pair currently governs Sources A+B, not extlib2. This analysis is what turning Source C on would buy.
   With strict precursor matching it fires on 2.5 % (base) or 2.0 % (floor) of molecules.
4. Everything below cos 0.80 is 120 hits of 3,000 in this sample, 3 of them correct (2.5 %), and essentially none
   of those hit molecules has its truth in extlib2 (truth_in_lib ≤ 0.01 in those bands); treat the `[0.78,0.80)`
   row as noise. The 12,000-molecule run is the sturdier read.
5. **The 15 ppm mass gate is orthogonal to the cosine and never bites where it matters**: of the 238 mass-rejected
   matches, 0 had cos ≥ 0.80. Its main work is throwing out cross-adduct precursor coincidences ([M+Na]+/[M+NH4]+/
   [M+K]+ queries that hit a [M+H]+ library row at the same `precursor_mz`: 0 of 55 [M+Na]+ matches survive).

## If we ship a change

1. `EXTLIB_TAU = 0.85` (0.88 if we conclude test coverage is ~1 %). Never below 0.80.
2. Add a 1 %-of-base-peak floor to both the query and the reference peaks before `calc_cosine` (cell 27, after
   L227 and L369) — best single change, +0.001 to +0.002 MRR over the base rule at equal TAU.
3. Leave sqrt alone; do not switch to linear intensities.
4. `EXTLIB_TIER2_TAU = None` or `0.80` (not 0.72); expect ~0 gain either way.

Reproduce: `py -3.14 -X utf8 analysis/deepseek/extprec.py [--n 3000|12000] [--tag ext]` →
`extprec_rows_{base,floor,linear}.csv`, `extprec_summary*.json`; tables via `extprec_report.py [ext]` →
`extprec_tables*.json`.
