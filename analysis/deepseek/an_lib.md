# AN_LIB — the two external spectral files do not raise the analogue channel

Read: `TASK_AN_LIB.md`, `analog.md` (the parent GO), `HANDOFF.md:2131-2132,2542`; `work/anlib/*`;
`ext/extlibA/` (`ext_meta.parquet`, `ext_mz.npy`, `ext_in.npy`), `ext/massbank/` (`spectra.parquet`,
`structures_with_fingerprints.parquet`); notebook `load_library` / `_nnet_lib_finish` /
`library_raw_edges` / `select_library_edges` from `kaggle/p514-kz/casmi26-p514-kz.ipynb`.

## Verdict: **NO-GO** — no patch

Adding `taeyangg4/casmi26-extlib-gnps-full` and `samartalwar/casmi-2026-spectral-library-massbankharmonized`
to the analogue library **does not change the deployed neighbour lists** in the warm regime — all **426/426**
slots are bit-identical (same `libkey`, max |Δcos| = 0.0) — so the shipped **+0.0775** is unchanged to every
digit printed. In the cold regime (query's own batch removed) it is worth **+0.00035 gain** (paired 95 % CI
[+0.0000, +0.0011], `p(Δ≤0)=0.36`), and that one-slot move is produced by **zero** external neighbours: it is
a reshuffle of *train* keys inside the retrieval's top-100 prefilter. External-only retrieval returns **1
neighbour for 1 of 100 molecules** and scores **+0.000** (worse than the spectrum model, Δ −0.0135).

The external files are not analogue fuel for this bench: **0/100** bench compounds occur in them, they add
**157 ext-only structures to 1,510,323 tier rows (0.01 %)**, and only **4 of 226** cold analogue slots (3 of 68
molecules) are external structures at all.

---

## 0. Instrument

Unchanged from the parent `analog.md`, so every number is directly comparable:

| item | value |
|---|---|
| bench | `big_depth`: 100 held-out sanpier-validation timsTOF class-3 truths |
| truth key | the query's own InChIKey-14 (`tasks = (key, key, …)`), removed from the library plus a canonical tautomer/stereo re-key |
| tier | PubChem ±10 ppm, median 14,034 rows / 11,534 distinct keys |
| retrieval | notebook `library_raw_edges` (τ 0.6, **top-100 prefilter**, ≥6 matches, exact modified cosine), top 5 |
| weights | `cos⁴` (what the notebook ships) |
| merge | frozen 5 slots at output ranks 2,4,6,8,10; `gain = 0.4 × (796/897) × mrr5` |
| cold | every `ingest_lib == 'enveda-180'` row removed |

**Cold-A = cold-B on this bench.** Excluding the query's own batch and excluding all `enveda-180` are the same
operation here: 91 of the 100 bench keys have a scorable `[M+H]+`/`[M-H]-` spectrum, and all 91 are
`enveda-180`; the other 9 have no scorable train spectrum at all. So the cold arm below is also the
competition-metric-key-clean arm.

## 1. What was added

Built with the notebook's own reducer (`_nnet_lib_finish`) and its own library format, so train and external
entries go through identical arithmetic.

| file | spectra / rows | kept | notes |
|---|---|---|---|
| `extlibA` (GNPS full) | 198,581 | 198,464 | **117 rows / 116 keys dropped: `source_library` contains NIST** (host rule) |
| `massbank-harmonized` | 139,744 | 104,472 | 35,272 rows are outside `[M+H]+`/`[M-H]-` or have no InChIKey. `source` is 100 % `MassBank`; the 238 rows whose *text* contains "nist" are `GeNISTein`, InChIKey substrings (`…JNISTB…`) and an author named Nistor — **no NIST spectra** |

Merged into the same `library[adduct] = {ptr,bins,amp,prec,ik}` format:

| library part | `[M+H]+` groups | `[M-H]-` groups | structures | build |
|---|---|---|---|---|
| `train_full` (shipped) | 243,924 | 98,447 | 261,867 | 412 s |
| `train_cold` (no enveda-180) | 78,728 | 33,457 | 87,068 | 520 s |
| `ext` (both files) | 110,096 | 4,864 | 111,692 | 14 s |

One real bug was found and fixed during the build: `extlibA`'s `ext_in` is already `sqrt(intensity/max)` while
`_nnet_lib_finish` takes the square root of its input, so passing it as-is double-roots the amplitudes. The
build squares it first (`an_lib_build.py:106-110`). Validation: for keys present in both train and ext the two
consensus spectra agree — median modified cosine **0.947** for `[M-H]-`, **0.525** for `[M+H]+` (8,938 and
4,523 shared groups), 32 % of shared pairs ≥ 0.9. The low `[M+H]+` agreement is itself informative: the GNPS
half is largely *different measurements* (multiplex-synthesis libraries, other CEs), not another view of the
Enveda spectra.

## 2. Result — retrieval and deployed gain

| variant | groups | structures | raw edges | slots | molecules | with 5 | top-1 modcos (med) | `rank_amax` mrr5 | **gain** | fused `m5_amax` | fused gain |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `warm_train` (shipped) | 342,371 | 261,867 | 2,769 | 426 | 89/100 | 82 | 0.863 | 0.21842 | **+0.07753** | 0.24117 | +0.08560 |
| `warm_train_ext` | 457,331 | 362,947 | 2,740 | 426 | 89/100 | 82 | 0.863 | 0.21842 | **+0.07753** | 0.24117 | +0.08560 |
| `cold_train` | 112,185 | 87,068 | 515 | 226 | 68/100 | 31 | 0.708 | 0.07958 | **+0.02825** | 0.08975 | +0.03186 |
| `cold_train_ext` | 227,145 | 188,167 | 451 | 226 | 68/100 | 31 | 0.708 | 0.08058 | **+0.02860** | 0.08933 | +0.03171 |
| `cold_ext` (external only) | 114,960 | 111,692 | 1 | 1 | 1/100 | 0 | 0.656 | 0.00000 | **+0.00000** | 0.01350 | +0.00479 |

Paired bootstrap vs `rank_model`, 4,000 draws:

| arm | Δ mrr5 | 95 % | p(Δ≤0) |
|---|---|---|---|
| `warm_train` | +0.20492 | [+0.16167, +0.24992] | 0.000 |
| `warm_train_ext` | +0.20492 | [+0.16167, +0.24992] | 0.000 |
| `cold_train` | +0.06608 | [+0.03299, +0.10292] | 0.000 |
| `cold_train_ext` | +0.06708 | [+0.03366, +0.10342] | 0.000 |

`warm_train` reproduces `analog.md` §4 exactly (0.21842 / +0.07753, fused 0.24117 / +0.08560, same CI).

**Warm is a zero, not a small positive.** `nb_warm_train` vs `nb_warm_train_ext`: 426 vs 426 rows, identical
`libkey` per slot **1.000**, identical `modcos` **1.000**, max |Δcos| **0.0**. With the same 5-slot merge the
gain cannot move, and it does not.

**Cold is +0.001 mrr5, against the 5-slot boundary, from train keys.** Paired difference `cold_train_ext −
cold_train`: **+0.00100 mrr5 = +0.00035 gain**, 95 % CI [+0.00000, +0.00106], `p(Δ≤0)=0.357`; **1 molecule
moved up, 0 down** (QENIEKBNMDEDCS, truth rank 6 → 5). Six molecules changed any analogue rank; all of them
sit between ranks 350 and 25,500 except that one. The fused arm got **worse** (0.08933 vs 0.08975) — the extra
slot is not signal.

## 3. Why the external files do nothing

1. **They contain none of the answers.** 0/100 bench compounds have any spectrum in the ext library (same check
   on `train_full`: 91/100).
2. **They are barely in the candidate window.** In the ±10 ppm tier, external structures appear for 61/100
   molecules, but structures that are *ext-only* (not in train) appear for 35/100 — **157 rows out of
   1,510,323 tier rows, 0.01 %**. Median tier size is 14,034 rows; an external neighbour has almost nothing to
   vote for.
3. **They are not close.** External-only retrieval: 1 raw edge for 1 molecule at modified cosine 0.656, below
   the deployed top-1 median of 0.863 and below the notebook's own τ = 0.6 + 6-match recall on this bench.
   The GNPS half is 98 % `MULTIPLEX-SYNTHESIS-LIBRARY-ALL-PARTITION-{1..6}` (194,652 of 198,581 rows) —
   synthetic patent chemistry — plus alkylamines; a different compound population from CASMI natural products.
4. **Even when they enter a list they do not hit.** In the cold lists, 25 of 226 slots differ between the two
   variants, but only **4 of those slots are external structures** (4 distinct keys, `BIFOGGKZZYWFLN`,
   `QHDDBBPPZMWDBU`, `TULRKWLEILMURO`, `YCFRTUATQMPLHW`, on 3 molecules). The other 24 are **train** keys
   shifted by the prefilter.
5. **The prefilter is the actual mover.** `library_raw_edges` keeps the top 100 prefilter candidates per query
   *before* the cosine cut, so adding 115 k external spectra changes *which* edges survive and can **reduce**
   the raw-edge count (2,769 → 2,740 warm; 515 → 451 cold). On QENIEKBNMDEDCS that is exactly what happens:
   the previous rank-1 train neighbour (`GRZFXWBIWWFKEK`, cos 0.641) drops out of the prefilter, every train
   neighbour moves up one, and a train neighbour (`OHNKBYDEXSZJRK`) enters at slot 5. **That molecule has zero
   external slots.** The only top-5 improvement in the cold arm is therefore an artefact of the candidate cap,
   not a new analogue.

## 4. Leak controls

- Truth removed by InChIKey-14 **and** by canonical tautomer/stereo re-key, as in the parent (`an_lib_edges.py:86`).
- 0/100 bench compounds occur in the external library (both adducts, all sources).
- 0 NIST-derived rows: 117 extlibA rows / 116 keys dropped; MassBank's `source` column is uniformly
  `MassBank`; the string matches are `Genistein` / InChIKey fragments / an author named Nistor.
- The warm lists are bit-identical to the shipped ones, so the parent's Tanimoto and constitution audits
  (`0/6,000`, max Tanimoto 0.898) apply to every number in this report unchanged.
- Cold is defined by removing the query's own batch table, not by touching the query spectrum.

## 5. The cold number is the useful one

`analog.md` still has no cold section; this run supplies it. Removing the query's own batch costs most of the
channel: 89 → 68 covered molecules, five neighbours 82 → 31, rows 426 → 226, top-1 modified cosine 0.863 →
0.708, and the deployed gain **+0.0775 → +0.0283** (fused +0.0856 → +0.0319). The external files do **not**
close that gap: +0.00035, indistinguishable from zero, and the fused arm falls.

So the two regimes the parent flagged in §7/§8 now have numbers: if the hidden test overlaps `train.parquet`
(identity regime) the channel is worth ≈ +0.0775; if it is a disjoint extract-style set (cold regime) it is
worth ≈ +0.0283. Neither is raised by attaching these two datasets.

## 6. Board context (12-03)

0.514 base; stronger ICE/GL mixing 0.509/0.509/0.510; `vt2` 0.504; NLC 0.514; `parent512` 0.514; prior
`1/(i+2)` 0.513. This task only asks whether more library data helps a channel that already works; it does not,
so there is nothing to promote and no notebook change to test on the board.

## 7. What would change the answer

- **A library that is closer to the query.** The failure is chemical, not arithmetic: 1 neighbour at 0.656 for
  the whole external corpus. A GNPS subset restricted to natural products / the same instrument and CE, or a
  larger MassBank natural-product slice, is the version of this idea that could work; the two shipped files
  are not it.
- **A bigger prefilter.** `top-100` is what lets extra candidates *evict* existing ones. That is a property of
  the notebook code, not of these files; the parent patch inherits it (and on this bench it costs at most a
  slot, not a molecule).
- **The hidden test's regime.** If it is cold and analogue-poor, the channel itself (≈ +0.028 floor) is the
  open question, not the library size.

## 8. Files and reproduce

| file | content |
|---|---|
| `an_lib_build.py` → `work/anlib/{train_full,train_cold,ext}.{npz,_struct.parquet}` | the three libraries, notebook reducer/format |
| `an_lib_edges.py` → `work/anlib/nb_<variant>.parquet`, `stats_<variant>.json` | five neighbour-list variants |
| `an_lib_nbdiff.py` | exact warm/cold list diff (426/426 identical; 88.9 % cold slots) |
| `an_lib_validate.py` → `work/anlib/validate.log` | shared-key cosine sanity; 0/100 bench compounds in ext |
| `an_lib_coverage.py` → `work/anlib/ext_tier_coverage.parquet` | ext structures in the ±10 ppm tier |
| `an_lib_nist.py`, `an_lib_nist2.py`, `an_lib_nistsrc.py` | NIST exclusion audit |
| `an_lib_extdelta.py`, `an_lib_extown.py` | paired cold delta, ext-owned slots, prefilter explanation |
| `an_lib_peek.py`, `an_lib_peek2.py`, `an_lib_sum.py`, `an_lib_warmchk.py`, `an_lib_prog.py`, `an_lib_mbcount.py` | inspection helpers |
| `an_lib_q.py` → per-molecule list inspection | the QENIEKBNMDEDCS / OZUIYPGAVFHXFQ lists |
| `work/anlib/massbank_nist_rows.parquet` | the 238 MassBank "nist" text matches (all false positives) |
| `analog_deployed_score.py` → `work/anlib/score_*.json` | deployed scoring at `cos⁴`, 8 workers |

```
python analysis/deepseek/an_lib_build.py                    # 412 + 520 + 14 s
python analysis/deepseek/an_lib_edges.py                    # 47 + 61 + 32 + 26 + 12 s
python analysis/deepseek/analog_deployed_score.py --nb anlib/nb_warm_train.parquet     --pow 4 --out anlib/score_warm_train.json     --workers 8
python analysis/deepseek/analog_deployed_score.py --nb anlib/nb_warm_train_ext.parquet --pow 4 --out anlib/score_warm_train_ext.json --workers 8
python analysis/deepseek/analog_deployed_score.py --nb anlib/nb_cold_train.parquet     --pow 4 --out anlib/score_cold_train.json     --workers 8
python analysis/deepseek/analog_deployed_score.py --nb anlib/nb_cold_train_ext.parquet --pow 4 --out anlib/score_cold_train_ext.json --workers 8
python analysis/deepseek/analog_deployed_score.py --nb anlib/nb_cold_ext.parquet       --pow 4 --out anlib/score_cold_ext.json       --workers 8
```

(`--out` is resolved against `analysis/deepseek/work`, so `anlib/...` is correct; `../anlib/...` fails.)

## 9. Summary

1. Warm: external library **bit-identical** top-5 lists (426/426, max |Δcos| 0.0) → gain **+0.0775 unchanged**.
2. Cold: **+0.02825 → +0.02860** (+0.00035, CI [0, +0.0011], p 0.36); fused arm *falls* 0.08975 → 0.08933.
3. External-only retrieval: **1 neighbour / 1 molecule**, gain **+0.000** (Δ vs model −0.0135).
4. 0/100 bench compounds in the external files; 157 ext-only tier structures of 1.51 M rows (0.01 %).
5. Only 4 of 226 cold slots are external structures; the single boundary hit is a **train-key prefilter
   reshuffle** on a molecule with zero external slots.
6. NIST rule respected: 117 extlibA rows / 116 keys dropped; MassBank is uniformly `MassBank`.
7. The cold regime itself costs the channel **+0.0775 → +0.0283**; the extra library does not fix that.
8. **NO-GO.** No notebook patch.
