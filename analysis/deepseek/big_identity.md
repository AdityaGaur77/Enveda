# Big identity test (Idea 3) — the 894 "in no database" truths are all in the pool, under the pool's key convention

**Verdict: GO — 894/894 (100 %) become pool hits, against a threshold of 45 (5 %). But the hit rate is 100 % because
the test was measuring the wrong thing.** Every one of the 894 timsTOF class-3 truths has a pool row with the
**identical SMILES string, identical formula and 0.000 ppm mass difference**; only the InChIKey-14 differs. The pool's
`key` column is the *tautomer-canonical* key of the structure (0.9981 of an 8,000-row sample equals canon of its own
SMILES), while `train.parquet`'s `inchikey14` is the *raw* key. The pool also happens to be the convention the
competition scores on — `nb_cells/c02.py` describes the metric as the "14-character tautomer-canonical `InChIKey`
connectivity block", and the frozen notebook's Stage 6 is titled "Metric-Exact Tautomer `InChIKey-14` Dedup". So class 3
was created by comparing a non-metric key against a metric-keyed column.

Threshold arithmetic: 5 % of 894 = 44.7, i.e. 45 truths must become hits for a GO.

Over the **full 4,243-row class-3 population**, 4,208 are in the pool by canonical key, a further 33 by verbatim SMILES
only, and **2 are not in the pool at all**. That is the size of the real residue: two molecules, neither timsTOF.

| test (n = 894) | hits | fraction | vs 5 % threshold (45) |
|---|---|---|---|
| pool, raw key (this is how class 3 was defined) | 0 | 0.0 % | NO-GO |
| **pool, canonicalised truth key** | **894** | **100.0 %** | **GO** |
| pool, verbatim SMILES (independent check) | 894 | 100.0 % | GO |
| PubChem tier, raw key | 793 | 88.7 % | GO |
| **PubChem tier, canonicalised truth key** | **98** | **11.0 %** | **GO** |
| PubChem tier, either key | 875 | 97.9 % | GO |
| specialty stores, raw key | 0 | 0.0 % | NO-GO |
| specialty stores, canonicalised truth key | 6 | 0.7 % | NO-GO |

---

## 0. What "class 3" actually was

`big_presence_stage4.py` computed `g['in_pool'] = g.index.isin(pool_keys)`, where `g.index` is `train.parquet`'s
`inchikey14` (raw, computed from the submitted structure) and `pool_keys` is the pool's `key` column (tautomer-canonical,
computed from the canonicalised structure). The two agree for 98.8 % of molecules; for the rest, the same structure is
scored absent. Cumulative effect on the train population:

| population | canonical key also absent | SMILES also absent | genuinely absent |
|---|---|---|---|
| all 4,243 class 3 | 35 | 151 (of which 149 present under another SMILES) | **2** |
| 908 timsTOF class 3 | 0 | 0 | **0** |
| 894 timsTOF, in no specialty store | 0 | 0 | **0** |

A 3,000-structure random sample of the whole train population gives the same picture: `key == raw` 3,000/3,000,
`key == canon` 2,963 (98.8 %), 37 raw-key-absent, **37/37** present by canonical key, 36/37 present by verbatim SMILES.

## 1. The mechanism, measured on the 894

Canonicalisation chain, in the order the brief asked for: largest fragment (`rdMolStandardize.FragmentParent`) → charge
neutralise (`Uncharger`) → tautomer canonical (`TautomerEnumerator`, max 256 tautomers / 2,000 transforms) →
stereochemistry stripped → InChIKey block 1 (14 chars). All 894 parse (894/894).

What each step actually does on this stratum:

| step | changes the key for |
|---|---|
| salt/largest-fragment strip | 0 / 894 (no salts here) |
| charge neutralise | 0 / 894 |
| stereo strip | 0 / 894 |
| **tautomer canonicalisation** | **894 / 894** |

So the residue is *entirely* mobile-H tautomerism, not salts, charge or stereo — which is exactly why it clusters in
the libraries that store neutral, protomer-rich structures. Row-level confirmation, not just set-level:

| check | count |
|---|---|
| pool row with the identical SMILES string exists | 894 / 894 |
| that row's `key` equals canon(truth) | **894 / 894** |
| that row's `key` equals the truth's raw key | 0 / 894 |
| formula identical, \|mass difference\| | 894 / 894, max 0.000 ppm |
| pool `src` of the matching row | src 1: 889, src 3: 5 |

Pool key-set size is 710,701 = row count (no duplicate keys), so a 14-char hash collision cannot explain 894/894.

## 2. Forward / reverse / both, per store

`RAW` = truth raw key in store keys (the definition class 3 used). `FWD` = canon(truth) in store keys (the store holds
the molecule under a variant form). `REV` = truth raw key in canon(store keys). `BOTH` = canon(truth) in canon(store
keys). Store key conventions were verified, not assumed:

| store | keys | key convention (measured) | RAW | FWD | REV | BOTH |
|---|---|---|---|---|---|---|
| pool, 710,701 rows | 710,701 | tautomer-canonical (0.9981 on 8 k) | 0 | **894** | 0 (≡ RAW: keys already canonical) | **894** |
| PubChem tier, 105,875,489 | 105,875,489 | raw (RAW 793 > FWD 98) | 793 | 98 | 0 | 29 * |
| extlib2 | 62,782 | raw (1,500/1,500) | 0 | 1 | 0 | 1 |
| extlibA | 147,414 | raw (1,500/1,500) | 0 | 0 | 0 | 0 |
| MassBank | 18,316 | raw (derived from `inchikey`) | 0 | 0 | 0 | 0 |
| LOTUS / LOTUS-M | 147,983 each | raw | 0 | 0 | 0 | 0 |
| MEGx | 6,246 | raw | 0 | 0 | 0 | 0 |
| Selleck | 3,339 | raw | 0 | 0 | 0 | 0 |
| NATx | 32,524 | raw | 0 | 0 | 0 | 0 |
| MACROx | 3,950 | raw | 0 | 0 | 0 | 0 |
| ChEBI/LMSD | 62,744 | raw | 0 | 0 | 0 | 0 |
| COCONUT (old) | 436,389 | raw | 0 | 0 | 0 | 0 |
| COCONUT-2026-10 | 466,617 | raw | 0 | 5 | 0 | 5 ** |

\* `BOTH` on the tier is restricted to the 60 structures closest in mass inside the truth's ±10 ppm window (median
14,023 rows in that window, median 51 canonical keys per window), because tautomer enumeration over 894 × 14 k structures
is not affordable. `RAW`/`FWD` are exact scans of all 105,875,489 keys.

On `REV`: canonicalising the pool keys cannot change them (0.9981 of the stored keys already equal canon of their own
SMILES; an 8,000-row sample re-derived from scratch returned `REV` 0), so the pool's reverse direction is identical to
its raw direction and adds no information. The informative reverse test is the row-level join in section 1: the pool row
carrying the truth's exact SMILES has the canonical key as its `key`. On the tier, `REV` is 0 because a truth's raw key
is never the canonical key of any form of that structure.

\*\* COCONUT and COCONUT-2026 are inside the pool by construction, so their hits are not new coverage; the one genuine
specialty-store hit is the extlib2 row. Conclusion for the specialty stores is unchanged: they do not hold these
molecules, except 1 extlib2 record.

**Tier coverage under either convention: 875/894 (97.9 %)**, 16 appearing under both keys, **19 appearing under
neither**. The earlier "743 of 4,243 not in the tier" reading was raw-key-only and is superseded.

## 3. Near twins (same formula, Tanimoto ≥ 0.9)

Definition: neutral parent (largest fragment, uncharged) formula must match, Morgan r=2 / 2048-bit Tanimoto ≥ 0.9, and the
pair must not share a canonical key (those are hits, counted above). Pool side is exhaustive over every formula-matching
row (median 50 rows per truth, 72,796 candidate pairs). Tier side is the 60 closest-by-mass structures per truth.

| test | truths with a ≥ 0.9 match | of which a *different* compound | best Tanimoto of a different compound |
|---|---|---|---|
| pool | 894 (always the identical SMILES row, T = 1.000) | **0** | — |
| tier, depth 60 | 23 | **0** | — |

No truth has a same-formula lookalike in the pool, so the 894 are not sitting next to a near-neighbour that a re-ranker
could have promoted in their place. This is the cleanest form of the finding: the pool contains *exactly* these
structures, once, with no ≥0.9 competitor in the same formula.

## 4. Ten example pairs

Truth key (raw, `train.parquet`) vs the pool row holding the identical SMILES string (canonical key). All ten have
`identical_smiles = True`, identical formula, 0.000 ppm mass difference, and the pool row is src 1.

| # | truth `inchikey14` | pool `key` | formula | SMILES (identical in both) |
|---|---|---|---|---|
| 1 | ABNVHVKLRCQXOW | MCZFFNCUELCXNJ | C16H19NO4 | `CC(C)C(C(=O)O)N1C(=O)C2C3C=CC(C4CC34)C2C1=O` |
| 2 | ISTNSSADIDGHPC | AADHANWUMDFRHO | C13H23N3O2 | `CC1CCNC(C)C1NCCN1C(=O)CCC1=O` |
| 3 | SEHJCABLYHBBKY | ABIAWBNGQLBNCG | C20H21ClN2O3 | `O=C1Nc2ccccc2C1CC(=O)N(CCCO)Cc1cccc(Cl)c1` |
| 4 | LKLIHPRHSUKSTF | ACFVOTDOJFCWOX | C17H19N3O6 | `CCN1C(=O)C2CN(C(=O)c3ccc(OCC(=O)O)cc3)CCN2C1=O` |
| 5 | QVMMGNWZJWIUAH | ACOFOKDWDJGALD | C19H20N4O2 | `Cc1cc(C)c(C#N)c(NCCN2C(=O)C3C4C=CC(C4)C3C2=O)n1` |
| 6 | GUEYOVFWCOCJJX | ADEFRVIDMKWOAG | C19H30N2O3 | `CC1CCC2C(=O)N(C)C(=O)C2C1C(=O)N(C)CC1CCCCC1` |
| 7 | PGIANRMXFCWMEW | ADKCABFYWNAUIT | C13H15N3O4S2 | `CC1CC(NC(=O)c2cc(O)n(C)n2)c2ccsc2S1(=O)=O` |
| 8 | VVTWNYOXOZLPIH | ADPYRTBGKDNCGY | C18H27N3O4 | `Cc1cc(O)cc(=O)n1CC(=O)N1CCCC(CN2CCOCC2)C1=O` |
| 9 | OWQNWKIEWWVLHT | AEERWFJMKIDKFA | C16H20N4O3 | `CCN1C(=O)C2CN(C(=O)c3cc[nH]c3C3CC3)CCN2C1=O` |
| 10 | URKJSKVDJFPMFH | AEPVSFVMKAGVOT | C21H22N2O3 | `O=C(CN1C(=O)C2C3C=CC(C3)C2C1=O)Nc1cccc2c1CCCC2` |

Further worked examples of the same pattern: `ACEBIUDAOIRZLK`→`DLFYPVUSWNBNEH`, `ACFMNEKIXCPEPN`→`OKWAIJIXLDLWEB`,
`ACSADJNXXIGCAE`→`GYZGLFXXUGLFIE`, `AEBSMLDCIQRWFP`→`SGLYOHNULALIJN`.

## 5. What this changes in `big_presence.md`

| claim in `big_presence.md` | status |
|---|---|
| 98.42 % pool coverage; 4,243 class-3 truths; "1,671/4,243 (39.4 %) in no local store" | **key-convention artefact.** Coverage by structure is 4,241/4,243; class 3 is mostly not absence |
| "894/897 timsTOF in no store, and 743 of the 4,243 not even in the 105.9 M tier" | 894 in no store is correct (raw-vs-raw, and those store columns are raw), but all 894 are in the pool; the tier holds **875/894 (97.9 %)** under one key or the other and 19 under neither, so at most 19 of this stratum are outside the tier. The "743 of 4,243" figure is the whole-population analogue and is raw-key-limited |
| per-store coverage percentages (LOTUS, MassBank, MEGx, Selleck, extlibA, extlib2) | **survive**, because those key columns are raw and were compared raw: the two stores sampled are 100 % raw-keyed. Only the pool column was mixed-convention |
| Idea 1 (inject MEGx/Selleck/MassBank) and Idea 2 (re-rank PubChem depth) | their *sizing* rests on the class-3 population and needs re-derivation against a metric-keyed population of 2 |
| Idea 3's premise ("the residue is not in any database") | **wrong**. There is no residue; the molecules are in the pool |
| Idea 3's GO/NO-GO | **GO at 100 %**, but the correct action is a one-line key fix, not a new pipeline stage |

Practical consequence for the scoring path: anywhere a query/truth key is compared against pool keys, canonicalise the
query key first (tautomer + stereo strip), or ~1.2–1.6 % of structures will look absent. The shipped path is already
correct on this: `chem.score_key` canonicalises the tautomer before taking the 14-char block (`vt_lib.py:146`), and
c35 keys its pool window with the stored `pkey` (`c35.py:137`), so both sides of that margin are canonical and the ranked
lists are not damaged. The damage is confined to analyses that join on `train.parquet`'s raw `inchikey14`, including
every "is X in the pool" statement in `big_presence.md`.

Arithmetic for section 0: 4,059 rows are in the pool under both tests, 33 under verbatim SMILES only, 149 under canonical
key only, and 2 under neither (4,059 + 33 + 149 + 2 = 4,243).

## 6. What was run, and with what leak status

No trained model is used anywhere in this job; no truth structure was inserted into any candidate set. Every number
below is a membership test of existing offline arrays against existing offline structures.

| script | population | leak status | result |
|---|---|---|---|
| `big_identity_canon.py` | 894 timsTOF no-store truths vs pool, tier (exact scan), tier depth-60 window | no model; truth never inserted | pool 0 raw / 894 canon / 894 verbatim; tier 793 raw / 98 canon |
| `big_identity_twin.py` | same 894, formula-matched pool rows + tier depth 60 | no model | 0 genuine near twins on either side |
| `big_identity_residual.py` | all 4,243 class-3 vs pool | no model | 4,092 verbatim, 4,208 canon, **2 residual** |
| `big_identity_storefwd.py` | 894 vs all 13 local stores | no model | 0 raw everywhere; +6 canon (5 COCONUT-2026, 1 extlib2) |
| `big_identity_tierunion.py` | 894 vs all 105,875,489 tier keys | no model | 793 raw, 98 canon, 875 either, 19 neither |
| `work/_idprobe6.py`, `_idprobe12.py`, `_idprobe14.py` | 3,000-train sample; 894 row-level join; store convention | no model | convention identified on both sides |

timsTOF stratum is reported separately throughout (908 class-3, 894 in no specialty store). The pool's 894 matching rows
are 889 src 1 and 5 src 3.

## 7. Limits

* The pool's stored key was taken as "tautomer-canonical" from an 8,000-row sample (99.81 % agreement with
  canon(own SMILES)) and from the row-level check on all 894 (pool key == canon(truth), 894/894). A per-row exact
  re-derivation of all 710,701 pool keys was abandoned: it costs the better part of an hour and cannot change a test
  that already succeeds 894/894 by verbatim SMILES.
* The tier `BOTH`/`REV` numbers are capped at 60 structures per truth inside the ±10 ppm window (median window 14,023
  rows). `RAW`/`FWD` are exhaustive over the whole tier.
* Truth canonicalisation is capped at 256 tautomers / 2,000 transforms per molecule. A handful of large natural products
  can exceed that; all 894 truths parsed and all 4,243 class-3 rows canonicalised, so no row was dropped, but an
  arbitrarily large tautomer space is truncated rather than searched.
* InChIKey-14 is stereo-free and isotope-free by construction, so "identical" here means identical constitution, which
  is exactly what the competition metric uses.
* The 19 truths in neither tier convention are the only candidates for a "tier cannot hold it" claim (2.1 % of the
  timsTOF stratum); their keys are in `work/big_identity_tierunion.json`.
