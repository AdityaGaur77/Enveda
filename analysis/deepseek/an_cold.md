# AN-COLD — does the analogue vote survive a library without the query's own batch?

**Verdict: GO.** Deleting every `enveda-180` row from the library does not kill the arm. With the
deployed choices (consensus library, `[M+H]+`/`[M-H]-`, `cos**4` weights, sum, λ=0.5) the analogue
channel still moves the truth in the ±10 ppm PubChem tier by **+0.083 mrr5** (95 % paired bootstrap
+0.050 … +0.120), i.e. **+0.034** in the `0.4 · 796/897 · mrr5` convention used by `analog.md`, versus
**+0.092** warm. Removing the two largest sources as well (`enveda-180` **and** `pluskal_ms2`) leaves
**+0.040 mrr5** (+0.017 … +0.066), **+0.019** in the headline convention. Every cold number is positive
with a CI that excludes zero. The arm degrades to roughly one third to one fifth of its warm value, not
to zero.

**Gate: NO.** No threshold on the two cheap statistics the notebook already has — top-1 neighbour
modified cosine and anchor count — separates the harms from the gains. The harmful votes are
*high-cosine* (0.61–0.89) and rare (1–3 per 100); every threshold that removes them also removes most of
the gain. The patched notebook therefore ships **ungated** (`min_cos=0.0`), with the gate available as an
opt-in knob and the cold diagnostics written to `analog_audit.json`.

---

## 1. What "cold" can be measured on this bench

The spec asks for two exclusions: the query's own `ingest_lib`/batch, and (separately) all `enveda-180`
rows. On this bench they are the **same experiment**: 99/100 truths appear only in `enveda-180`, and the
100th appears in `enveda-180`, `gnps` and `pluskal_ms2`. Excluding the query's own `ingest_lib`
(`enveda-180`) removes the identical row set as excluding all `enveda-180` rows, so the two requested
scenarios collapse into one. I report that one, plus a harsher variant, so the floor has a slope:

| scenario | library rows | deployed library groups | queries with ≥1 anchor | base mrr5 | arm mrr5 | net Δmrr5 | headline gain | 95 % CI (Δmrr5) |
|---|---|---|---|---|---|---|---|---|
| warm (full train) | 2,539,608 | 342,371 | 89/100 | 0.0135 | 0.25908 | **+0.24558** | **+0.09196** | +0.1998 … +0.2912 |
| cold: no `enveda-180` | 1,385,823 | 112,185 | 68/100 | 0.0135 | 0.09658 | **+0.08308** | **+0.03428** | +0.0500 … +0.1196 |
| colder: no `enveda-180` + no `pluskal_ms2` | 858,242 | 66,895 | 50/100 | 0.0135 | 0.05350 | **+0.04000** | **+0.01899** | +0.0173 … +0.0660 |

"Headline gain" is `0.4 · (796/897) · mrr5_arm`, the convention of `analog.md` and `analog_audit.md`;
"net Δmrr5" subtracts the same base under the 5-slot convention (`1/(2r)`, base 0.0135; the score
script's `1/r` base is 0.027). Both are reported because the headline number does not subtract the base;
the audit's warm figure was +0.0937 from the bench's 30-peak neighbour list, and the deployed full-library
list here gives +0.0920, so the warm control is reproduced within 0.002.

The cold library is genuinely cold: of its 1,385,823 rows only **1,184 are timsTOF**. It is effectively a
cross-instrument library (Orbitrap 745,562; QTOF/LC-ESI-QTOF 230,418; QFT 132,366; …). The query spectra
are timsTOF.

## 2. Is the cold gain real analogue chemistry, or a cross-source duplicate?

It is analogue chemistry. For every cold neighbour I checked whether the anchor's **molecule** also has an
`enveda-180` row in train:

| | warm | cold | colder |
|---|---|---|---|
| anchors whose molecule also appears in `enveda-180` | 96.2 % | **9.7 %** | 6.7 % |
| queries with ≥1 such anchor | 89/89 | 19/68 | 8/50 |

and restricting to queries whose anchors are **all chemically exogenous** (no anchor molecule anywhere in
`enveda-180`):

| scenario | queries | Σ Δmrr5 | mean Δmrr5 | 95 % CI |
|---|---|---|---|---|
| cold, pure-exogenous | 49 | +4.54 | +0.0927 | +0.042 … +0.148 |
| colder, pure-exogenous | 42 | +3.00 | +0.0714 | +0.027 … +0.121 |

So the cold signal is not the same molecule re-deposited by another lab. The nearest cold neighbour has a
median modified cosine of 0.68–0.71 among the 68/50 queries that have an anchor (0.65/0.30 over all 100,
counting the empty retrievals as zero), versus 0.851 warm; the truth's own Tanimoto to the anchors is
0.08–0.71: these are structural analogues, not identities.

**Leak check (cold lists).** Recomputed the frozen competition identity `metric_identity` from
`analysis/formulainj/_frozen/cells/f47.py` `(canonicalised InChIKey-14, heavy-atom composition)` for all
226 (cold) and 149 (colder) neighbours against the 100 truth SMILES (all 100 available). Also the author's
raw-key / stereo-stripped-tautomer key and a desalted/uncharged parent key. Hits:
`same_metric 0, same_canon 0, same_parent 0, same_san 0, raw_key 0` in both lists. The cold library has no
`enveda-180` row at all, so the truth's own spectrum is absent by construction.

## 3. The gate question

Per-molecule 5-slot mrr of the deployed arm (`rank_m5_amean`) minus `rank_model`; a molecule is "harmed"
when the analogy vote lowers it. Gate = keep the vote only when top-1 cosine ≥ τ and anchor count ≥ n
(anchor count is the number of distinct structures above the retrieval tau, before the 5-anchor cap).

Ungated totals (Σ Δ over 100): warm **+24.56** (60 gain / 3 harm), cold **+8.31** (25 / 2), colder **+4.00**
(12 / 1).

| gate | warm ΣΔ (kept) | cold ΣΔ (kept, harmed) | colder ΣΔ (kept, harmed) |
|---|---|---|---|
| none (τ=0.6) | +24.56 (89) | +8.31 (68, 2) | +4.00 (50, 1) |
| **cos ≥ 0.65** | **+24.56 (87)** | **+7.39 (51, 1)** | **+2.90 (39, 1)** |
| cos ≥ 0.70 | +23.56 (82) | +5.02 (35, 1) | +1.65 (18, 1) |
| cos ≥ 0.75 | +22.06 (76) | +3.10 (23, 1) | +0.65 (9, 1) |
| cos ≥ 0.90 | +11.93 (30) | 0 (0) | 0 (0) |
| anchors ≥ 2 | +24.56 (87) | +5.68 (53, 1) | +2.03 (35, 1) |
| anchors ≥ 5 | +22.56 (82) | +3.17 (31, 1) | +0.65 (17, 1) |

The harmful molecules are:

| molecule | cos1 | anchors | warm base→arm | cold base→arm | colder |
|---|---|---|---|---|---|
| `MRUNOWWCFGFQIB` | 0.605–0.875 | 1 or 5 | 2→3 | 2→138 | none |
| `JYXCOOHJWASZGT` | 0.786 | 5 | 1→2 | none | none |
| `ZSAKFWCZHBMQEH` | 0.870–0.887 | 5 | 5→26 | 5→141 | 5→26 |

`ZSAKFWCZHBMQEH` is harmed in **all three** scenarios with a strong anchor and five anchors; its truth is
not an analogue of the anchors (`truth_tmax` 0.19–0.31), so no spectral-confidence statistic can see the
mistake. A cosine floor high enough to drop it (≥ 0.90) drops every cold query and 70 % of the warm ones.
The only cheap gate with **zero measured warm cost** is cos ≥ 0.65: it trims the single low-confidence cold
harm and loses 11 % of the cold gain, 27 % of the colder gain. In expectation that trade is **negative**
(cold: −0.0033 headline from the lost gain vs +0.0009 from the removed harm), and it gets worse the colder
the library is. Hence: ship ungated.

Anchor count is not a usable substitute: the harms have 1–5 anchors, and `n ≥ 2` costs more cold gain than
the cosine gate while leaving the same high-cosine harm.

## 4. What this establishes, and what it does not

- **Establishes:** with the deployed library rules and the truth's own key excluded, the analogue vote
  keeps a positive, significant gain when the library contains no `enveda-180` row at all (+0.083 mrr5,
  +0.050…+0.120), and remains positive when `pluskal_ms2` is removed too (+0.040, +0.017…+0.066). The
  signal survives on queries whose anchor molecules are entirely absent from `enveda-180` (49 queries,
  +0.093, +0.042…+0.148). There is no metric-identity leak in either cold list.
- **Does not establish:** that a hidden set with **no structural analogues at all** in train gains
  anything. For such queries the retrieval returns nothing (`n_analog = 0` for 32/100 cold and 50/100
  colder), the overlay leaves the list byte-identical, and the contribution is exactly zero. The floor is
  therefore 0, not negative, unless a spurious high-cosine anchor exists — which is precisely the
  `ZSAKFWCZHBMQEH` failure, 1/100.
- The 5-slot mrr proxy (`1/(2r)` for the truth's fused tier rank) is the convention inherited from
  `analog.md`; the real `_analog_merge` keeps `base[0]` at rank 1 and inserts new structures at
  2,4,6,8,10. A truth already at base rank 1 (e.g. `JYXCOOHJWASZGT`) is therefore probably **not** harmed
  by the real merge even though the proxy says −0.25. This makes the measured harm an upper bound.
- The cold library still contains other-instrument spectra of *analogous* molecules; the experiment
  removes the query's own source, not all knowledge of its chemical neighbourhood. That is the requested
  scenario, but it is a stress floor, not the expected deployment: at submission time the library is the
  full train, which is the warm (or better) case.
- The in-cold gain in the *pure* analogue rank (`rank_amax`) is +0.066 cold but only +0.0115 colder
  (−0.0145…+0.0390, not significant); in the colder library the deployed fusion with the model is what
  carries the significance. The arm is not a standalone rescuer at that depth.
- Batch granularity: `ingest_lib` is the only batch-like column in `train.parquet`. A finer
  plate/sample batch is not recorded, so "own batch" cannot be tested more narrowly than the source.

## 5. Deployment

`analysis/deepseek/casmi26-p514-analog-cold.ipynb` is the shipped `kaggle/p514-analog/casmi26-p514-analog.ipynb`
with one changed cell (the ANALOG overlay):

- `_analog_overlay(..., min_cos=0.0, min_anchors=1)` — opt-in cold gate; default off, i.e. byte-identical
  overlay behaviour to the shipped cell.
- `_analog_pass()` helper + audit fields `gate`, `gated_out`, `anchor_cos_top1_median`, so a run on a thin
  library is visible in `analog_audit.json` even with the gate off. If the operator wants the insurance,
  pass `min_cos=0.65`.
- Version `analog-1.1.0-cold`. All failure paths still leave `submission.csv` byte-identical (unchanged
  guards: session budget, column/round-trip/order checks, concurrent-change checks, atomic replace).
- Validation: JSON loads, all 24 non-magic code cells compile (the 3 IPython-magic cells are untouched),
  gate unit tests pass, 1,020,040 bytes (< 1,048,576), metadata unchanged. An end-to-end Kaggle run was
  not possible offline (needs the Kaggle inputs); the patched cell was executed in-process to exercise its
  definitions.

## 6. Reproduce

```
py -3.14 -X utf8 analysis/deepseek/an_mkcold.py --drop enveda-180 --out train_no_enveda.parquet
py -3.14 -X utf8 analysis/deepseek/an_mkcold.py --drop enveda-180,pluskal_ms2 --out train_no_enveda_pluskal.parquet
py -3.14 -X utf8 analysis/deepseek/an_cold_nb.py --train analysis/deepseek/work/an_cold/train_no_enveda.parquet --out an_cold_enveda_neighbors.parquet
py -3.14 -X utf8 analysis/deepseek/an_cold_nb.py --train analysis/deepseek/work/an_cold/train_no_enveda_pluskal.parquet --out an_cold2_neighbors.parquet
py -3.14 -X utf8 analysis/deepseek/analog_deployed_score.py --nb an_cold_enveda_neighbors.parquet --pow 4 --out an_cold_enveda.json --workers 4
py -3.14 -X utf8 analysis/deepseek/analog_deployed_score.py --nb an_cold2_neighbors.parquet --pow 4 --out an_cold2.json --workers 4
py -3.14 -X utf8 analysis/deepseek/an_cold_leak.py
py -3.14 -X utf8 analysis/deepseek/an_cold_extra.py
py -3.14 -X utf8 analysis/deepseek/an_gate.py --extra an_cold2.json
py -3.14 -X utf8 analysis/deepseek/an_patch_nb.py
```

Artifacts: `work/an_cold/train_no_enveda.parquet` (1,385,823 rows), `train_no_enveda_pluskal.parquet`
(858,242), `work/an_cold_enveda_neighbors.parquet`, `work/an_cold2_neighbors.parquet`,
`work/an_cold_enveda.json`, `work/an_cold2.json`, `work/analog_deployed_w4.json` (warm control),
`work/an_cold/*.txt` (logs), `casmi26-p514-analog-cold.ipynb`.

No files outside `analysis/deepseek/` were written; no Kaggle, web, git push, or submission.
