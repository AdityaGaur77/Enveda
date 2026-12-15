# Sources A and B: direct-hit precision per cosine band (GNPS rebuild + MassBank, cell 27)

**Verdict: on the only labelled deck we have, Sources A and B have essentially no coverage, so every
cosine band they fire in is decoys. Do not lower `EXTLIB_TAU` and do not enable a tier-2 band.**

- A contains **26 of the 182,941** enveda-180 structures (0.014 %) and B contains **2** (0.001 %). The 3,000-molecule
  sample (and its 311-molecule validation subset) contains **none** of them.
- Consequently all 1,391 A / 1,335 B / 1,706 A+B mass-gated hits in the sample are decoys: measured precision is
  **0.000 in every band that has a hit**, and both break-even tests fail.
- `[0.80,0.88)` (rank 1, needs > 0.44): **0/2** correct (A 0/0, B 0/2) → keep off.
- `[0.72,0.80)` (rank-2 hedge, needs > 0.08): **0/1** (A), **0/1** (B), **0/2** (A+B) → keep off.
- At `EXTLIB_TAU = 0.80` the overlay fires on 0.07 % of queries (2/3,000, A+B base; A never fires) and both are
  wrong → ≈ −0.0003 MRR. Lowering to 0.72 adds two more wrong promotions → ≈ −0.0006 MRR. The default is inert,
  and lowering it is a small, pure loss on this deck.
- This is a **coverage** result, not a cosine-shape result: when A does contain the truth, its best cosine is
  usually below 0.80 (control below), and Source C's 1.4 % coverage — the only source where a low band came close
  — lives entirely in MSNLIB natural-product spectra, which A includes 54 rows of and B none.

## What was reproduced (step 1)

`analysis/deepseek/extprec_ab.py` copies cell 27 (`_apex_extlib_overlay`) Source A L250–297 and Source B L299–331
verbatim, with the same query loading, max-over-spectra rule, K=4, 15 ppm gate, strict precursor window
(`prec·10e-6 + 0.002`) and Stage-7 cosine as `extprec.py` (see `extprec.md`); the two sources are concatenated A
first and stable-sorted on `precursor_mz` (L385–388, `EXTLIB_CROSS_ADDUCT=False`).

| piece | cell 27 lines |
|---|---|
| A: `ext_meta.parquet` + index-aligned `ext_mz.npy`/`ext_in.npy`; drop `source_library` containing `NIST`; drop `exact_mass <= 0`; per row `mode`, `prec`, `adduct`, `nm`, peaks `(mz>0)&(it>0)`, drop <3, sort mz | L250–297 |
| B: `ext/massbank/spectra.parquet`, `(~is_casmi_subset) & smiles.notna()`, `adduct=[M+H]+/[M-H]-`, `prec = exact_mass + 1.007276·mode`, peaks `(mz>0)&(it>0)`, drop <3, sort mz | L299–331 |

Local inputs actually used (auto-discovery is "shortest path", as in the cell):

- **Source A** `ext/extlibA/`: 198,581 rows; 117 NIST rows dropped → 198,464 spectra / 147,414 structures.
  `BUILD.json` shows the build is **98 % MULTIPLEX-SYNTHESIS-LIBRARY-ALL (194,652 rows)** plus small GNPS/MassBank
  slices — it is *not* a GNPS-full/MSNLIB build. No `ext_mass.parquet`, so `exact_mass` falls back to
  `precursor_mz − ADDUCT_DELTA[adduct]` exactly as the cell does. Stored `ext_in` is `sqrt(intensity/max)`; the
  cell then sqrt's it again in `calc_cosine` — reproduced as-is.
- **Source B** `ext/massbank/spectra.parquet`: 139,744 rows; 139,096 kept after the cell's filters → 124,160
  spectra / 20,142 structures. The local columns match the cell (`smiles`, `exact_mass`, `ion_mode`, `mzs`,
  `intensities`, `is_casmi_subset` all present), so both sources were analysed.

Queries unchanged from `extprec.py`: `ingest_lib == 'enveda-180'`, `default_rng(0)`, first 3,000 structures
(18,895 spectra); truth = scorer key (parse → `RemoveStereochemistry` → `TautomerEnumerator` → InChIKey[:14]).

## Coverage — the whole story

Raw-key overlap of the library's own `inchikey14` (A) / `inchikey`[:14] (B) with the 182,941 enveda-180
structures, and with the 3,000-query sample:

| library | spectra | structures | overlap with population | share | in 3,000 sample | in 311 val |
|---|---|---|---|---|---|---|
| A (GNPS rebuild) | 198,464 | 147,414 | 26 | 0.0142 % | 0 | 0 |
| B (MassBank) | 124,160 | 20,142 | 2 | 0.0011 % | 0 | 0 |
| C (extlib2, context) | 487,481 | 62,782 | 2,231 | 1.22 % | 42 | 2 |

In the sample, all 42 overlapping extlib2 structures are **MSNLIB** rows; extlib2's MassBank subset also has 0
overlap with the sample, consistent with B. So A/B are not broken relative to C — they are different libraries
with different coverage.

## Table 1 — measured precision per band, base (exact Stage 7)

n = 3,000 molecules; hits passed K≥4 and the 15 ppm gate. `prec` is `—` when no hit exists.

| band | A n / corr / prec | B n / corr / prec | A+B n / corr / prec |
|---|---|---|---|
| [0.90,1] | 0 / 0 / — | 0 / 0 / — | 0 / 0 / — |
| [0.80,0.88) | 0 / 0 / — | **2 / 0 / 0.000** | **2 / 0 / 0.000** |
| [0.78,0.80) | 0 / 0 / — | 0 / 0 / — | 0 / 0 / — |
| [0.75,0.78) | 0 / 0 / — | 1 / 0 / 0.000 | 1 / 0 / 0.000 |
| [0.72,0.75) | 1 / 0 / 0.000 | 0 / 0 / — | 1 / 0 / 0.000 |
| [0.65,0.72) | 2 / 0 / 0.000 | 4 / 0 / 0.000 | 6 / 0 / 0.000 |
| **totals** | **1,391 hits / 0 correct** | **1,335 / 0** | **1,706 / 0** |

Max cosine observed: A 0.725, B 0.849, A+B 0.849. **Validation subset (311 molecules):** 151 / 148 / 182 hits and
**0 correct**; every one of those hits is below 0.65, so all six band cells are 0/0. A+B source mix: base
A 1,037 / B 669.

## Table 2 — 1 %-of-base-peak floor variant

Floor applied to both sides before the cosine (the variant that won on Source C).

| band | A n / corr | B n / corr | A+B n / corr |
|---|---|---|---|
| [0.80,0.88) | 0 / 0 | 0 / 0 | 0 / 0 |
| [0.75,0.78) | 0 / 0 | 1 / 0 | 1 / 0 |
| [0.72,0.75) | 0 / 0 | 0 / 0 | 0 / 0 |
| [0.65,0.72) | 2 / 0 | 2 / 0 | 4 / 0 |
| **totals** | **1,179 / 0** | **614 / 0** | **1,381 / 0** |

All 0 correct; max cosine A 0.719, B 0.765, A+B 0.765 (the floor lowers the top cosines and removes the two
≥ 0.80 B hits, so it changes nothing qualitative here). Validation: 133 / 67 / 149 hits, 0 correct.

## Is the zero a bug? Positive control on the only true pairs that exist

All 26 A-overlapping and 2 B-overlapping structures were run through the same `run()` (`extprec_ab_control.csv`):

| source | truth-present molecules | hit found | correct | correct cosines |
|---|---|---|---|---|
| A base | 26 | 24 | **11** | 0.831, 0.829, 0.793, 0.789, 0.785, 0.761, 0.725, 0.704, 0.637, 0.609, 0.452 |
| A floor | 26 | 21 | **11** | same, max 0.832 |
| B base / floor | 2 | 1 | **1** | 0.934 |

So the pipeline recovers truth when truth is present (A 11/26, B 1/2); the random sample simply contains no true
pairs. Note also the shape: only **2 of A's 11** correct hits reach 0.80 and 7 reach 0.72 — A's true pairs are
mostly low-cosine, which is why a TAU change can only matter at very high library coverage.

## Table 3 — activation count vs TAU (base, cumulative cos ≥ TAU)

| TAU | A n / corr | B n / corr | A+B n / corr | A+B ΔMRR (rank 1, gain = prec − 0.44) |
|---|---|---|---|---|
| 0.90 | 0 / 0 | 0 / 0 | 0 / 0 | 0 |
| 0.85 | 0 / 0 | 0 / 0 | 0 / 0 | 0 |
| **0.80 (current)** | **0 / 0** | **2 / 0** | **2 / 0** | **−0.0003** |
| 0.78 | 0 / 0 | 2 / 0 | 2 / 0 | −0.0003 |
| 0.75 | 0 / 0 | 3 / 0 | 3 / 0 | −0.0004 |
| 0.72 | 1 / 0 | 3 / 0 | 4 / 0 | −0.0006 |
| 0.65 | 3 / 0 | 7 / 0 | 10 / 0 | −0.0015 |

Every activation at every threshold is wrong. The floor variant is smaller still (A+B: 0.80 → 0, 0.72 → 1, all
wrong). For reference, Source C at 0.80 fires on 2.5 % of molecules; A+B here fires on 0.07 %.

## The two questions, directly

1. **[0.80,0.88), rank 1, break-even 0.44:** measured **0.000** (A+B 0/2; B 0/2; A 0/0). Source A never fires in
   this band at all: it has 2 control true pairs here (2/26 = 7.7 %), so the expected true activations are
   3,000 × 0.000142 × 0.077 ≈ **0.03 per 3,000 queries**, with 0 decoys observed — safe but unusable. The only
   activations are B's 2 decoys (0.840, 0.849), and neither has its truth in B. Do not lower TAU to feed it.
2. **[0.72,0.80), rank-2 hedge, break-even ~0.08:** measured **0.000** (A 0/1, B 0/1, A+B 0/2). The stratified
   estimate for A is right on the 0.08 edge (5/26 control true pairs vs 1 decoy per 3,000 ⇒ ≈ 0.08 at the actual
   0.014 % coverage), i.e. a coin flip with n=1 — no evidence to justify the swap. B has no correct hit in either
   target band among its 2 true pairs, so no coverage level makes its bands useful.

**Coverage needed to clear break-even** (from the control true-pair rates and the observed decoy rates):
A `[0.72,0.80)` needs ≈ 0.015 % coverage for the 0.08 hedge (actual 0.0142 %, borderline) and ≈ 0.14 % for the
0.44 rank 1 (10× actual). With Source C's 1.4 % coverage the same A shape would give precision ≈ 0.9 at 0.72 —
again: this is a coverage verdict, not a cosine verdict.

## Caveats

1. **Zero true pairs in the sample** means the band table measures decoys, not precision; `prec` is undefined
   (reported as `—`) where n=0 and 0.000 where n>0. With n=2 in `[0.80,0.88)` the 95 % interval on precision is
   essentially the whole unit interval, so the honest read is "no evidence", not "certified zero".
2. The 26-molecule control is biased to well-studied compounds and is 26 points; treat its rates as indicative.
3. This deck is the enveda-180 screening deck, the only labelled population available offline. The CASMI challenge
   queries are a different population and are out of scope; Source B additionally excludes `is_casmi_subset`, so it
   cannot see challenge truths by construction.
4. The 15 ppm gate does real work on A: 1,163 of 2,554 matched A spectra are mass-rejected (mostly cross-adduct
   `[M+Na]+`/`[M+NH4]+` precursor coincidences); B rejects 136. In this sample none of the rejected best hits is the
   truth, so the gate costs no correct hits.
5. Local Source A is 98 % MULTIPLEX per `BUILD.json`, so "GNPS rebuild" is a misnomer for this copy; the MSNLIB
   natural-product coverage that makes Source C work is largely absent from A and entirely absent from B.

## If we ship a change

1. Leave **`EXTLIB_TAU = 0.80`** for Sources A+B. Do not lower it: the observed bands below 0.80 are decoys, and
   A/B coverage is 0.014 % / 0.001 %.
2. Set **`EXTLIB_TIER2_TAU = None`** (leaving 0.72 costs ~−0.0001 MRR and buys 0; it fires on 0.07 % of queries).
3. The public-library value is in Source C's MSNLIB component, not in A or B: that is where the 1.40 % coverage
   lives, and `extprec.md`'s `TAU = 0.85–0.88` + 1 % floor recommendation applies there.

Reproduce: `py -3.14 -X utf8 analysis/deepseek/extprec_ab.py [--n 3000] [--tag ...]` →
`extprec_ab_rows_{A,B,ApB}_{base,floor}.csv`, `extprec_ab_summary.json`; band tables via
`analysis/deepseek/_ab_tables.py` → `extprec_ab_tables.json`; positive control via
`analysis/deepseek/_ab_control.py` → `extprec_ab_control.csv`.
