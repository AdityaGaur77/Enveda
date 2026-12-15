# Plan — TiFP: a non-library timsTOF spectrum → fingerprint ranker

**Verdict first: do not spend the 27 GPU-hours.** The channel is well-posed, the code runs, the
ceiling is real — and the specific lever it pulls has already been measured twice in this repo, once
offline (+0.017 on the NP subset) and once on the public board (−0.002). Details and the arithmetic
are in §7. What is worth doing instead costs **0 GPU-hours** (§8).

Everything below is the design that *would* be built, written so that the falsifier in §8 is
unambiguous. Numbers are measured on this machine unless a file is cited.

---

## 1. The channel, stated precisely

Today the `nospec` channel scores a candidate structure by `fp · FPNet(spectrum)`, where FPNet
comes from `ds_code` (`casmi/fpnet.py`, 40 k-step recipe). It is a *fingerprint predictor*: spectrum
in, Morgan-2048 out, rank candidates by dot product.

TiFP is a second, independently trained instance of that same channel, differing in three ways:
it is trained only on decoy-clean libraries, it is trained with explicit same-formula hard negatives,
and it carries an element head so the encoder must commit to a composition. Nothing else about the
pipeline changes: no new candidate source, no post-hoc λ, no gate on `library_max`.

Code, all in `analysis/inrank/`:

| file | role | status |
|---|---|---|
| `tifp.py` | model + featurisation + loss + checkpoint loader | runs |
| `train_smoke.py` | one real training step on a filtered `train.parquet` slice, CPU | runs in **29 s** (output in §9) |
| `eval_panel.py` | 250-molecule panel, three masks, MRR@25 + top-1, importable | runs |
| `ASSETS.md` | what is actually inside each downloaded bundle | done |

## 2. Training data — built from `data/train.parquet` only

`train.parquet` is 2,539,608 rows with columns `ingest_lib, normalized_smiles, inchikey14,
molecular_formula, ionization_mode, instrument_type, adduct, precursor_mz, precursor_error_ppm,
ms2_mzs, ms2_normalized_intensities, …` (no `molecule_id` / `spectrum_id`).

**Libraries kept** (9): `pluskal_ms2` 527,581 · `riken` 347,171 · `gnps` 220,849 · `massbank`
101,727 · `mona` 92,416 · `spectraverse` 50,933 · `msdial` 40,765 · `drug_plus` 2,545 · `masaryk`
652 → **1,384,639 rows / 95,157 structures**.

**Libraries dropped, and why:**

- `enveda-180` (1,153,785 rows, 182,941 structures, 100 % timsTOF). This is the decoy trap. The 400
  visible-test spectra are timsTOF duplicates of these rows, and their train annotation is a
  *same-formula decoy*, not the truth. Training on it teaches "this spectrum → the wrong isomer",
  which is worse than teaching nothing. `ds_timstof` trains on it down-weighted 0.35× and its
  checkpoint is therefore unusable for test rows — the only available full trainer in the bundles is
  the one contaminated one.
- `enveda-np-examples` (1,184 rows, 250 structures, all timsTOF) — this *is* the evaluation panel.
  Never in training, never in a negative pool.

**Leak control beyond the library filter.** Dropping the two libraries is necessary but not
sufficient, because the panel molecules also appear in `gnps`/`mona`/`riken` under other accessions.
So the training set additionally excludes any row whose `inchikey14` (raw) or whose tautomer-canonical
`scorer_key` is in the panel's 250 identities, mirroring the 28,015-key asserted exclusion list used
for `kaggle/mist_ft`. The query's own spectra are therefore absent from **every** training-derived
channel: positives, negatives, and the reference-spectrum index used by the `lib` diagnostic.

**Same-formula hard negatives.** Ranked by how hard the negative set is: over the 95,157 structures
there are 38,687 distinct formulas, structures-per-formula p50 **1**, p75 **2**, p90 **5**, p95 **8**,
p99 **19**, max **58**. **75.5 %** of structures have ≥1 same-formula sibling; **32.5 %** have ≥7.
So:

- if the formula class has ≥ K members → sample K distinct same-formula structures (**exact same
  mass by construction — true isomers, the only negatives that matter**);
- else → top up from the ±15 ppm near-mass window excluding the same formula, which is the fallback
  `ds_timstof` already uses;
- K = 31 in the real run (32-way softmax), K = 7 in the smoke script.

**Augmentation:** merge 2–3 spectra of the same structure (different CE/adduct) at p=0.5, the
`ds_code` recipe. No simulated spectra — that is the MIST-4M lever and it costs more GPU than the
whole budget buys.

## 3. The model

`tifp.py:TiFP`, 5.02 M parameters at 2048 bits.

- **Peak token**: 4 raw features (`m/z/1000`, `√I`, `log1p(100 I)/log 101`, `(precursor−m/z)/1000`)
  plus sin/cos of (m/z, neutral loss) at 10 octave frequencies `2^k π` → 44 dims → `Linear(44→256)`.
  Top 96 peaks by intensity, above 0.5 Da below the precursor.
- **CLS token**: learned vector + `MLP(4→256)` on (precursor/1000, collision energy/100, CE-known,
  polarity) + `Embedding(17→256)` on the adduct.
- **Encoder**: 4 × pre-norm `TransformerEncoderLayer(d=256, h=8, ff=1024, dropout 0.1)`, then
  `LayerNorm`.
- **Heads**: `Linear(256→256)` L2-normed embedding; `Linear(256→2048)` FP logits; `Linear(256→10)`
  element counts. Molecule tower: `log1p(FP)` → `Linear(2048→512)` → `LayerNorm` → `GELU` →
  `Linear(512→256)`, L2-normed.
- **Loss**: `BCE(FP)` + 0.5 · `CE` over `[truth, K same-formula decoys]` scored as
  `fp·z/√nbits` + 0.1 · `MSE(log1p element counts)`.
- **Optimiser**: AdamW 3e-4, wd 0.05, betas (.9,.98), 2 k warm-up + cosine to 2 %, bf16, EMA 0.999.

### Why this is not the MIST / FRIGID / GLACIER line

Those three were all *pretrained-elsewhere, then fused here*, and all three failed for reasons that
are recorded in `HANDOFF.md`:

| line | what was run | offline | public board |
|---|---|---|---|
| MIST | MS-GPT release, λ-swept into the existing rank | 0.687 on the 102 *unseen* panel structures (vs FPNet 0.391) | **0.445 / 0.411 / 0.405** at λ = 0.5 / 2 / 2+gl1, vs 0.461 best |
| GLACIER | stock + 3 fine-tunes (ftA/ft2) swapped in | 0.638 → 0.707 top-1 on r1bench | 0.467 / 0.478, vs 0.480 |
| FRIGID | fine-tuned MIST fp → FRIGID de novo → rank-2 insert | fr. top-1 26.7 % on the panel's own timsTOF spectra, fp Tanimoto **0.594** | **0.490** vs 0.492 |

Three structural differences, each aimed at one of those failures:

1. **No foreign pretraining.** MIST's 0.687 was on 102 structures it had seen in NPLIB1 (106/248
   panel structures are in that train split). FRIGID's 1 B-molecule pretraining set may contain the
   panel NPs outright. TiFP starts from random weights and sees only 9 audited libraries minus the
   panel, so a 0.6 offline number here means something.
2. **No λ.** MIST and GLACIER were judged by sweeping a fusion weight, which is how a 0.687 offline
   number became 0.405 on the board. TiFP's accept rule is measured at λ = 0: it must beat FPNet
   like-for-like inside the same channel, or it is rejected. There is no weight to tune and therefore
   no weight to overfit.
3. **Same-formula negatives every step, and the element head.** In-batch InfoNCE half-solves isomer
   discrimination by accident; with 32.5 % of structures having ≥7 isomers, an explicit 32-way
   same-formula softmax makes the objective the actual task. The element head removes the shortcut of
   matching a mass-defect pattern without committing to a composition — the same reason
   `ds_code/casmi/fpnet.py` carries one.

Also, explicitly **not** built: any cell gated on `library_max >= 0.825`. Every such gate
(graft/graftu/graftu3/graftus) has been a no-op on test at 0.509.

## 4. Evaluation protocol — the 250-molecule panel, three masks

Protocol copied from `ext/dmitriigluzdov__casmi26-natural-product-panel-benchmark`, the only offline
split that has tracked the public board: 250 `enveda-np-examples` structures, 1,184 timsTOF spectra,
merged per (structure, polarity) → **380 queries** (130 of the 250 structures have both polarities);
every query ranked against the structures inside **±10 ppm of its measured neutral mass**.

Note on the query count: the published 0.581/0.589 numbers are `n = 499` because that harness groups
by (structure, **adduct**) — 519 before its own peak-usable filter — giving a median window of 54
instead of 33. So 0.589 is a **reference band, not an identical protocol**; the accept bar below is
set 0.051 above it precisely so that the protocol difference cannot manufacture a pass, and the honest
baseline is to re-score an incumbent checkpoint through this same script.

Candidate pool = `train.parquet` structures (275,798) ∪ LOTUS (`ds_lotus/natural_products.parquet`,
149,983, CC0-1.0) = 414,073, of which **13,334 metric identities** fall inside a panel window
(6,621 in train, 7,667 in LOTUS). Window sizes after dedupe to metric identity: p50 **33** (measured
by the stub run), p90 ~146, max 285 — small enough that MRR@25 is a strict metric and top-1 is not
noise-dominated.

| mask | candidates | what it measures |
|---|---|---|
| `lib` | full window, reference spectra still in the library | the leaky number every earlier offline benchmark reported. **Diagnostic only.** If `lib` ≫ `nospec`, the gain is recall of the query's own spectrum, not chemistry. |
| `nospec` | full window, fingerprint channel only | **primary accept/reject.** This is the score column TiFP would replace. |
| `dbdrop` | truth removed from the training-derived pool; only LOTUS structures available | generalisation to identities no train row can reach. Coverage is printed: LOTUS holds 196/250 panel molecules, so ≥54 are unreachable by any model and the ceiling is ~0.78 before scoring. |

The harness is validated by a random-weight run (`eval_panel.py --stub`): **`lib` 0.904 MRR@25 /
0.839 top-1** — a model with no trained weights at all "wins" 84 % of queries once the library cosine
is available — against **`nospec` 0.202 / `dbdrop` 0.224** for the same random weights. The leak is
that large, which is why the 0.93-class offline numbers never moved the board, and why `nospec` is the
only mask allowed to accept.

**Pre-registered accept rule** (fixed before any GPU hour; `eval_panel.verdict()`):

```
accept  iff  nospec.MRR@25 >= 0.640  AND  nospec.top1 >= 0.470  AND  dbdrop.MRR@25 >= 0.760
             scored on the full panel (380 queries); a run with n < 350 is void
reject  otherwise, and the numbers are recorded in HANDOFF and the line is closed.
```

Incumbent bar, same protocol: FPNet A **0.581 / 0.421**, A+B **0.589 / 0.429**, top-25 0.95. Public
board noise on ~130 molecules is ±0.016 and deltas below 0.008 are ties, so a bar of 0.640 (+0.051) is
deliberately set where a **rejected run is the expected outcome.** That is the point: this channel has
to clear noise by a margin, not tie it.

`dbdrop` on the panel is not a substitute for the real `dbdrop` mask (public board removes the truth
from the *PubChem* pool, and `pubchem_candidates.parquet` has no SMILES), so it is a lower bound on
that scenario, not a prediction of it.

## 5. Cost

Measured on this machine / from the bundles, not estimated:

| item | cost |
|---|---|
| one full run: 40,000 steps × bs 256 = 10.24 M samples | **≈ 4 h on 1×T4**, ≈ 2 h on 2×T4 (throughput 1,512 samples/s measured on `ds_timstof`: 768 k samples in 507.8 s on 2×T4) |
| 3 seeds for a CI | 12 h |
| 2 ablations (no element head; in-batch negatives instead of same-formula) | 8 h |
| 1 clean re-run of the `ds_timstof` harness to sanity-check the loader | 0.2 h |
| **total** | **≈ 20.2 GPU-h**, leaving 6.8 h of the 27 for one failed iteration |
| panel cache build (`eval_panel.py --build-cache`), one off, CPU | **674 s** (tautomer-canonical keys for 13,487 structures); later runs are seconds |
| smoke test | 29 s CPU |

## 6. Notebook

One notebook, **9 code cells** (Kaggle T4×2, dataset = the 9-library slice + the panel exclusion key
list, both private): (1) config/paths; (2) filtered parquet read; (3) structure table — Morgan-2048,
exact mass from formula, element targets; (4) same-formula negative index; (5) model; (6) train loop
with EMA; (7) val MRR@25 by identity-disjoint fold; (8) checkpoint + panel eval; (9) submission
writer — **built, gated off, not pushed**.

## 7. Is it worth 27 GPU-hours? No.

Three numbers decide it, and none of them is a projection:

1. **The fingerprint channel is the weaker channel already.** On the panel's np rows
   (`work/frigid/mist_rerank_fair.json`, 2,116 candidate rows, fine-tuned MIST fp, each candidate
   scored under *its own* formula — the fair version), fingerprint Tanimoto **alone** scores
   **0.5913 MRR** against a fused pipeline base of **0.7348 on the same candidate rows**. The best
   measured fusion is `A + 0.5·tan` = **+0.0166** [0.0071, 0.0256]. That +0.017 is the whole ceiling,
   and it was obtained with a fingerprint predictor whose Tanimoto on exactly these timsTOF spectra is
   **0.594** — produced by a 1 B-param pretrained model plus 7.5 h of timsTOF fine-tuning. From 9
   libraries and 20 GPU-h, TiFP will not beat 0.594. So the realistic gain is **≤ +0.017 offline**, on
   the np subset only.
2. **The window is not the limit; the encoder is, and it is already at its price.** On the 246
   panel molecules whose truth is inside the PubChem window (median **5,617** candidates), raw
   `fpnet_score` alone gives MRR@25 **0.400** / top-1 **0.256**, with the truth in the top 25 for
   79.3 % and inside the window for **246/246**. So there is headroom in the encoder in principle —
   but every point of it has to be bought with fingerprint quality, and (1) says the price is already
   above what this data can pay.
3. **Transfer is zero, measured.** The one time a strictly better fingerprint predictor was inserted
   into this channel, it returned **−0.002** on the board (p492-frigid 0.490 vs p492 0.492) while
   being clearly positive offline. MIST: 0.687 offline → 0.405–0.445 on the board. GLACIER
   fine-tunes: do not transfer. Three independent measurements of the same offline-to-board
   translation, all ≈ 0.

**Expected public-board gain: 0.000 ± 0.005. Cost: 20 of 27 GPU-hours. Do not build it.**

## 8. The single cheapest falsifying experiment

**Score `ds_nas/fpnet_tf.pt` on the local panel pool window under `nospec`.**

That checkpoint is the one model on this machine that is *already* decoy-clean (its config excludes
both `enveda-np-examples` and `enveda-180` by library), *already* trained on this same corpus, and
*already* measured at **0.5729 isomer MRR@25 / 0.4279 top-1** (its own identity-disjoint split, not
the §4 protocol — which is exactly why it is worth re-measuring here) — i.e. statistically level with
the incumbent 0.589 / 0.429. It cost 5.5 h of T4 that are already spent.

- **Cost: 0 GPU-hours.** 2–4 h of CPU to re-instantiate its 64×68 peak encoder (its `fpnet_tf.pt`
  ships without code; the 17 metadata dims and the sinusoidal frequency layout are the only unknowns,
  and `ds_nas/fpnet_tf.pt` + `fpnet_report.json` pin both).
- **Decision rule:** if a model at 0.573 isomer MRR, trained on more data with more GPU than TiFP
  would get, cannot reach **≥ 0.609** (0.589 + 0.020) on the panel `nospec` window, then TiFP cannot
  either, and the channel is closed without training anything. 0.609 is the "there is signal here"
  bar; the 0.640 shipping bar in §4 is a strictly harder question asked only if this one passes.
- **Fallback answer already on disk:** if the loader rebuild stalls, `results_fingerprint_seen_unseen.json`
  already contains the same verdict — FPNet A/B are `ds_code` holdout-fold models with the panel
  excluded, and they land at 0.581/0.589 with `full1` (panel in training) at 0.928. The gap between
  0.589 and 0.928 is recall, and recall of the query's own spectrum is precisely what does not
  transfer to the hidden timsTOF lists.

## 9. Exact fallback if the falsifier somehow passes

Ship nothing new. Keep the current submission untouched, and if the channel is inserted, insert it as
one extra column only: `z(score)` added at weight ≤ 0.25 to the existing np-subset rerank, keep-rank-1
fixes only, behind the `p492-frigid` fail-safe (assert rank 1 unchanged, revert on any exception,
`library_max` gate **not** used). Measured expectations for that shape of change, from
`mist_rerank_fair.json`: np `A+0.25tan` **+0.0162** [0.0091, 0.0234], `rank+0.5ll_keep1` **+0.0053**.
On a ~130-molecule board that is 0–2 molecules. If the falsifier fails — which is what §7 predicts —
record the line as closed in `HANDOFF.md` next to FRIGID, with the three numbers from §7, so it is not
re-opened.

## 10. Provenance / compliance

- Training data: `data/train.parquet` only. No NIST spectra, no NIST-derived weights anywhere in the
  pipeline; the only "NIST" string in the bundles is a periodic-table mass constant in
  `ds_code/casmi/chem.py`, which is not the NIST library.
- `ds_sota/spec2fp_model.pt` is **excluded** — no README, licence, training code, log or validation
  number, so its weights cannot be audited (`ASSETS.md` §4).
- LOTUS table is CC0-1.0 with a build receipt; `ds_code` is MIT. `ds_timstof` and `ds_nas` declare no
  licence, so neither their weights nor their derived features enter a submission — `ds_timstof` is
  used as an architecture reference only, `ds_nas` as the falsifier's read-only probe.
- The competition RDKit is 2026.03.3; identity is the tautomer-canonical InChIKey14, recomputed here,
  not copied from any table.
