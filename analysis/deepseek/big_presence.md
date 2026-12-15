# Big idea D — which database holds the missing truths?

**Verdict: none of the specialty stores does. For the stratum that looks like the hidden test (timsTOF
measurements) the specialty stores hold 3 of 897 class-3 truths. The only store that holds them is the
105.9 M PubChem tier the pipeline already ships — but the truth sits at a median documentation-popularity
rank of 2,690 inside the ±10 ppm same-mass window, so the channel's 25 slots never reach it. The
addressable loss is retrieval depth inside PubChem and a residue that is in no database at all; it is
not a missing catalogue. Numbers below are leak-free in the sense that matters here: no trained model is
used to build or rank anything, and the truth is never inserted into a list by hand.

---

## 0. Why the obvious class-3 set does not exist offline

The sanpier validation split cannot measure class 3. The 710,701-row candidate pool covers **27,382 of
its 27,383** truths, because that split is drawn from the same public-train structure list the pool was
built from (`pool src=1` = 248,440 train structures, `src=2` = 436,515 COCONUT, `src=3` = 25,746
COCONUT-2026-10 add-on; the three are key-disjoint).

The labelled population that does mirror "truth is in no candidate list" is the public-train structures
**absent from that pool**: 4,347 of 275,810 (1.58 %); 4,243 after the 157–1159 Da / valid-SMILES filter.
For these the pool channel provably cannot propose the truth, and they have real spectra. Their store
coverage is the measurement. Caveat that must travel with every number below: this population is only
1.6 % of public train while the hidden class 3 is 40–45 %, i.e. the hidden molecules are *harder* than
this set, so all coverage figures here are an **upper bound** for them.

> **Correction (see `big_identity.md`).** This population is largely an artefact of key convention: the pool's
> `key` column is the tautomer-canonical InChIKey-14 (the competition's own metric), while `train.parquet`'s
> `inchikey14` is raw. Of the 4,243, **4,241 are in the pool** by canonical key or by verbatim SMILES and only
> **2 are genuinely absent**; all 908 timsTOF class-3 rows are present, with an identical SMILES string. Read
> every "absent from the pool" count in this report as "absent under raw-key matching", not as a missing
> structure. Store coverage counts are unaffected (those key columns are raw and were compared raw).

Of the 4,243, **897 are timsTOF** — the instrument family of the hidden test. That is the stratum the
answer has to be read from.

---

## 1. Q1 — which candidate sources does `kaggle/a511-nist/casmi26-a511-nist.ipynb` use?

The notebook reads no structure file directly; the pinned 0.465 pipeline is embedded as `FROZEN_B64`
(cell 12) and its stores come from attached Kaggle datasets (`V43_DATASET_SOURCES`, frozen cell 54, and
the attribution/licence table in cell 58):

| Candidate source | What is used | Kaggle dataset |
|---|---|---|
| Pool (Engine 1 + 2 base) | 710,701 structures = 248,440 train + 436,515 COCONUT + 25,746 COCONUT-2026-10 add-on | `ahmedberatozer/casmi26-v2-pool` |
| COCONUT 2.0 | 436,389 structures, 6,930-bit packed fingerprints (same structures as pool `src=2`) | `prvsiyan/coconut-casmi26-candidates` |
| COCONUT 2026-10 keys | 723,896 keys (466,617 with monoisotopic mass) — the `src=3` add-on | `yangkuangou/coconut-2026-10-casmi26-keys` |
| ChEBI + LIPID MAPS | 62,744 structures appended to the Engine-2 pool at load time (frozen f32 `build_pool`) | `prvsiyan/chebi-lipidmaps-casmi26` (copy of `sergiomalv/casmi-chebi-lmsd-structures`) |
| PubChemLite | 385,760 CC0 candidates "absent from COCONUT", second engine | `franciscoangulo/casmi26-pubchemlite-cc0-candidate-fingerprints` (from `cosmicbe/casmi26-pubchemlite`) |
| PubChem tier | 105,875,489 structures + 6,930-bit fingerprints; structure-only index | `ahmedberatozer/casmi26-pubchem-tier` |
| PubChem documentation prior | `pc_lsid` (substance records) + `pc_lpmid` (PubMed), `pop = log1p·+log1p·` | `dmitriigluzdov/casmi26-pubchem-popularity-prior` |
| LOTUS / NPAtlas | 153,964 NP keys, used for (a) NP annotation and (b) the **15 ppm backfill** into empty slots (Stage 6) | `dmitriigluzdov/casmi26-natural-product-knowledge-table` |
| Reference library (spectra) | 2.54 M training spectra + 751 public MassBank/MoNA/GNPS records (469 structures) | `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets` |
| Forward models / rankers | FPNet full1, fp-models-v2, GLACIER, ICEBERG, frag_rescore | `ahmedberatozer/*`, `prvsiyan/*` |

Not sources of this notebook: `data/analyticon` (NATx/MEGx/MACROx) and `data/selleck`. Those catalogues
are the earlier `vcat` idea, not part of the 0.511 line. `ext/pubchem_sources` is not a structure store;
it is PubChem's source table (`sourcetable.json`) plus per-structure vendor-source bitmasks
(`pc_vflags.npy`). PubChemLite is a notebook source but is **not** present locally, so it is the one
source I could not score.

## 2. Q2/Q3 — which local set holds the class-3 truths, and at what same-mass cost

4,243 class-3 structures; a "hit" is an InChIKey-14 match in the store; "marg. decoys" = median number
of same-mass (±10 ppm) keys the store would add **that the pool window does not already contain**, i.e.
the real dilution of injecting it.

| store | size | hits all | rate | hits timsTOF (of 897) | marg. decoys/mol |
|---|---:|---:|---:|---:|---:|
| extlib2 (MoNA/GNPS/MassBank externals) | 62,782 | **2,301** | 54.2 % | 3 | 1 |
| LOTUS (2023-01-06 release, already inside the pool) | 147,983 | 888 | 20.9 % | 0 | 1 |
| MassBank structures | 18,316 | 480 | 11.3 % | 0 | 0 |
| MEGx (Analyticon NP extract) | 6,246 | 197 | 4.6 % | 0 | 0 |
| Selleck | 3,339 | 139 | 3.3 % | 0 | 0 |
| extlibA | 147,414 | 93 | 2.2 % | 0 | n/a |
| NATx | 32,524 | 0 | 0 % | 0 | 0 |
| MACROx | 3,950 | 0 | 0 % | 0 | 0 |
| COCONUT 2.0 (`prvsiyan`) | 436,389 | 0 | 0 % | 0 | 3 |
| COCONUT 2026-10 | 466,617 | 0 | 0 % | 0 | 0 |
| ChEBI·LIPID MAPS | 62,744 | 0 | 0 % | 0 | 3 |
| **PubChem tier** | 105.9 M | **3,500** | 82.5 % | **796** | 8,328 rows / 4,255 keys |
| none of the stores above | — | **1,671** | **39.4 %** | **894** | — |

Four things fall out of this table:

1. **The zero rows are zeros by construction, not by accident.** COCONUT, COCONUT-2026-10, LOTUS and
   ChEBI/LIPID MAPS are already inside the 710 k pool, so a structure that is in them and missing from
   the pool cannot exist. The 888 LOTUS hits are exactly the LOTUS entries the pool build dropped.
   A store that is already shipped can never be the answer to class 3.
2. **Only extlib2 covers a large share, and that share is circular.** Every extlib2 hit comes from
   `gnps` (828), `riken` (420), `massbank` (197), `mona` (93), `pluskal_ms2` (715) — the same public
   libraries `train.parquet` is made of. On the competition's own `enveda-180` library it is 4/898 and
   LOTUS/MassBank/MEGx/Selleck are 0/898.
3. **On timsTOF the specialty stores are empty: 3 hits in 897, all extlib2.**
4. **PubChem already holds 82.5 % (88.7 % of the timsTOF stratum).** The store is not missing; the slot
   is. A median 8,328 same-mass PubChem rows (4,255 distinct keys) per molecule is why the wide-pool
   experiment lost.

## 3. Q4 — the best truth-hits-per-decoy route, measured

Route: inject the store's structures as a *candidate source* and rank the merged list with the untrained
MetFrag-lite (`frag_rescore`, cfg=None — the forum-default setting; no trained model, so no leak).

Test 1 (`big_presence_test.py`, run): 470 class-3 molecules across the five covering stores. Candidate
list = closest 60 pool structures within ±10 ppm (all decoys for these molecules, i.e. today's list)
plus up to 40 store structures. Untrained scorer ranks the merged list.

| | n | top-1 | top-5 | top-25 | MRR | median rank |
|---|---:|---:|---:|---:|---:|---:|
| class-3, store injected | 470 | 0.2 % | 43.6 % | 75.5 % | **0.212** | 7 |
| by store: extlib2 | 109 | 0.0 % | 60.6 % | — | 0.280 | 4 |
| MassBank | 79 | 1.3 % | 41.8 % | — | 0.228 | 7 |
| LOTUS | 102 | 0.0 % | 36.3 % | — | 0.187 | 9 |
| Selleck | 83 | 0.0 % | 41.0 % | — | 0.187 | 11 |
| MEGx | 97 | 0.0 % | 36.1 % | — | 0.168 | 9 |
| control, truth already in pool (pool list only) | 113 | **49.6 %** | 76.1 % | 93.8 % | **0.614** | 2 |
| control, store added on top | 113 | 49.6 % | 76.1 % | 93.8 % | 0.614 | 2 |
| control where the store fires (≥1 new key) | 38 | 55.3 % | — | — | 0.658 (same before) | — |

So injection **works and costs nothing where it fires** (dilution ΔMRR = 0.000, median 1–5 extra
same-mass keys), but it only recovers a truth at rank 1 one time in 500. It buys recall into ranks 2–25,
not rank 1.

Test 2 (`big_presence_test2.py`, run): 250 sampled timsTOF class-3 truths that *are* in the PubChem
tier. Truth's documentation-popularity rank inside its ±10 ppm window: **median 2,690**; **2 %** of
truths are inside the top-60 by popularity, i.e. inside anything the channel could afford to score.
Among those 60, `frag_rescore` put the truth at rank 1 in 1/5 cases (n=5, not usable as an estimate).

**Gain arithmetic** (MRR@25 on ~125 molecules; one rank-1 = 1/125 = 0.008; class 3 ≈ 0.40 × 125 = 50
molecules): gain = 50 × q × MRR / 125 = 0.4 · q · MRR, where q = the share of hidden class-3 truths the
store covers.

* store injection: MRR 0.212 → gain = 0.085 · q. Measured q on the timsTOF stratum = 0.003 → **+0.0003**;
  q on the library stratum ≈ 0.60 → +0.05, but that is not the hidden stratum.
* PubChem depth (oracle, perfect ranker): 50 × 0.89 × 1.0 / 125 = **+0.36**; realistic with the
  untrained scorer and 8,328 rivals is far below the +0.015 bar, and the wide-pool LB run already lost.

---

## Idea 1 — inject the vendor/NP catalogues that the pool does not contain (MEGx, Selleck, MassBank)

**Mechanism.** MEGx (6,246), Selleck (3,339) and MassBank structures (18,316) are *not* in the 710 k
pool. Add them as a fourth candidate channel: ±10 ppm window, capped at 25 keys, scored by the existing
untrained `frag_rescore`, merged at ranks 2–25 only, gated to molecules whose pool window is thin
(< 5 candidates of the truth's formula).

**Oracle upper bound.** MEGx+Selleck+MassBank cover at most 816/4,243 = 19.2 % of the residual (union
before overlap) at a measured marginal cost of 0–1 decoys per molecule. At perfect ranking on those
19.2 %: 50 × 0.192 × 1.0/125 = **+0.077**.

**Realistic gain, with evidence.** Test 1 gives MRR 0.168–0.228 for these three stores, i.e.
0.4 × 0.19 × 0.20 = **+0.015** *if* the hidden class-3 population resembles the residual. It does not:
on the timsTOF stratum these three stores hold 0/897. Realistic gain on the hidden test ≈ **0**.

**Why it is not what failed.** Not the wide PubChem pool (this adds 0–1 marginal same-mass keys, not
8,328), not `extlib2` spectral gating at TAU 0.78 (no cosine involved), not `vcat` (that promoted a
catalog candidate to rank 1 and needed q ≥ 3.5 %; this one never touches rank 1).

**GO/NO-GO test (< 1 day).** Run the same injection on the timsTOF stratum only. GO if ≥ 1 % of timsTOF
class-3 truths are covered *and* the merged list puts ≥ 10 % of them in the top 5. **Already run: 0/897
covered → NO-GO.**

## Idea 2 — treat PubChem depth, not breadth, as the target: re-rank the same-mass window for thin-pool molecules

**Mechanism.** 82.5 % of the residual (88.7 % of the timsTOF stratum) is already inside the 105.9 M
tier. For molecules whose pool window holds no structure within 20 ppm of the precursor-derived neutral
mass, score the PubChem same-mass window with `frag_rescore` *before* the documentation prior and admit
the top 3 to the tail of the list. That is a re-rank of an already-attached store, not a new source.

**Oracle upper bound.** 50 × 0.887 × 1.0 / 125 = **+0.355** (perfect ranker, whole stratum recovered).

**Realistic gain, with evidence.** The truth sits at median popularity rank 2,690 inside a window of
~8,300 same-mass rows and only 2 % are inside the top-60; an untrained fragment scorer has no
demonstrated ability to lift a truth past 8,000 formula isomers (test 2: 1 of 5 in the affordable 60).
Realistic **≤ +0.01**, and the wide-pool LB experiment (−, not +) is the prior for this direction.

**Why it is not what failed.** It does not widen any list; it changes *which* 25 of an existing window
are scored, and only for molecules where the pool window is effectively empty. But it is close enough to
"wide PubChem pool" that it needs the LB evidence first.

**GO/NO-GO test (< 1 day).** On 300 timsTOF class-3 truths, take the top-60 same-mass PubChem
structures and compare the truth's rank under documentation prior vs prior + `frag_rescore`. GO if the
combined scorer lifts top-10 recall above the prior by ≥ 5 points. **Pre-check already run: 2 % of the
truths are inside any 60-slot view at all → the test can only be run on 2 % of the population.**

## Idea 3 — the residue is not in any database; the only remaining cheap lever is identity, not presence

> **Superseded by `big_identity.md`.** The premise is wrong: the "residue" is in the pool. The GO/NO-GO below
> returned **894/894 (100 %)** pool hits after canonicalising the truth key, because the pool is keyed on the
> tautomer-canonical InChIKey-14 (the metric's convention) and `train.parquet`'s column is raw — 894/894 have an
> identical SMILES string, formula and 0.000 ppm mass. Across the whole 4,243-row population only 2 structures are
> genuinely absent. Idea 3 should be recorded as a key-convention fix, not a presence or identity stage.

**Mechanism.** 1,671/4,243 (39.4 %) and **894/897 of the timsTOF stratum** are in no local store, and
743 of the 4,243 are not even in the 105.9 M tier. Those cannot be recovered by any presence change.
What remains testable is that the *structure* is in the pool under a different identifier (salt,
tautomer, stereo, charge) while the organizer's InChIKey-14 differs: the pool window always contains a
same-mass structure (median 43), so a tautomer/salt normalisation could convert "absent" into "present".

**Oracle upper bound.** If every residual truth were an identity variant already in the pool: 50 × 1.0 ×
(fraction convertible) / 125 = +0.40 at the ceiling; nothing in the data suggests more than a few per
cent are true variants.

**Realistic gain, with evidence.** None measured. `uniqpost`/`lookup`/`formula` normalisations are
already closed with flat-to-negative results, so the prior is ≈ 0.

**Why it is not what failed.** It is not a new scorer and not a generator; it is an identifier
canonicalisation applied to the *query key* before window matching (the pipeline canonicalises
candidates, not the query).

**GO/NO-GO test (< 1 day).** For the 894 timsTOF truths in no store, canonicalise the truth SMILES
(tautomer + salt strip + charge) and re-test pool membership. GO if ≥ 5 % of the 894 become pool hits.
Not run (deprioritised behind Ideas 1–2).

---

## What was run, and with what leak status

| script | population | leak status | result |
|---|---|---|---|
| `big_presence_audit.py`–`audit3.py` | sanpier validation NP subset (2,623) | leak-free for a model, but **not** for presence: the pool contains 27,382/27,383 validation keys | pool-relative class 3 = **0/2,623** (234/2,623 only if class 3 is defined against the PubChem tier) → the split cannot measure class 3 |
| `big_presence_stage4.py` | 275,810 public-train structures vs the 710 k pool | no model; truth membership only | 98.42 % pool coverage; 4,243 class-3; table above |
| `big_presence_test.py` | 470 class-3 + 113 control, spectra from `train.parquet` | untrained scorer, truth never inserted | MRR 0.212 class-3 (0 today), 0.614 control, dilution 0.000 |
| `big_presence_test2.py` | 250 timsTOF class-3 truths inside the PubChem tier | untrained scorer | truth's popularity rank median **2,690**; 2 % inside top-60 |

timsTOF stratum is reported separately everywhere (897 truths; 3 covered by a specialty store; 796–807
in the PubChem tier; 0/897 for LOTUS, MassBank, MEGx, Selleck, extlibA).

## Limits

* The class-3 population is public train minus the pool (1.6 %), not the hidden test (40–45 %). The
  hidden molecules are harder, so coverage here is an upper bound; the *ordering* of stores is the
  transferable result, and on the timsTOF stratum that ordering is: PubChem ≫ extlib2 ≫ nothing.
* PubChemLite (385,760 candidates, a real a511 source) is not attached locally and is the one store this
  audit cannot rule out. It is already a notebook source, so it cannot explain a truth absent from the
  submitted 25 either.
* Everything above is a *presence* result. No trained re-ranker is involved, so none of it repeats the
  offline-wins/leaderboard-loses pattern.
