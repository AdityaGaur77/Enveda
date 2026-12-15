NO-GO

# T13_MULTI — are several spectra per molecule wasted by the merge? Price of a per-spectrum max-vote rank-1 rule

Bottom line: **no, the merge does not waste the extra spectra, and no vote rule can be priced.** On the r5 clean bench the
mandated rule has **zero reach** (92/116 lists have one spectrum, 24 have two, and at n=2 a "2 of 2" vote only fires when both
spectra name the same candidate — which in all 9 such pairs is already the base leader). The deployment-shape mock (K=3,
88 keys x 2 triple constructions) does produce fires, and there the vote looks strong — until the **merge control**: scoring the
*same three spectra* once through the production merged path gets **the same or more** rank-1 hits than the vote
(27 vs 24 of 46 on `e3`; 34 vs 33 on `e3div`). The vote is a noisier estimator of the quantity the merge already computes.
All of the mock's apparent gain comes from *which spectra* are used, not from aggregating them differently.

| price (r5 clean, 116 lists, unless marked) | fires | fix/hurt | units | halves | control | verdict |
|---|---:|---:|---:|---|---:|---|
| unanimity, 4-model per-spectrum vote | 0 | 0/0 | 0.00 | 0.00 / 0.00 | — | **no reach** |
| majority / plurality, 4-model | 0 | 0/0 | 0.00 | 0.00 / 0.00 | — | **no reach** |
| `leadnone` (promote when the base leader is nobody's argmax) | 4 | 1/1 | +0.25 | 0.00 / +0.25 | jitter p95 +0.50 | within noise |
| `conf_best` tie-break, pairs only (24 lists) | 8 | 2/2 | +0.25 | −0.50 / +0.75 | — | sign split |
| `peak_best` tie-break, pairs only (24 lists) | 11 | 0/4 | −2.00 | −0.50 / −1.50 | — | dead |
| **oracle** over the 15 disagreeing pairs | 15 | 3/0 | +1.75 | — | — | unreachable ceiling |
| K=3 `e3` unanimity — 4-model (offline only) | 8 | 2/0 | +1.63 | +0.67 / +0.96 | shuffle p95 +0.50 | both fixes already merged |
| K=3 `e3div` majority — 4-model (offline only) | 21 | 10/1 | +6.23 | +3.41 / +2.82 | shuffle p95 −0.00 | **beaten by merge** |
| K=3 `e3` unanimity — exportable V9+CP | 9 | 3/2 | +0.96 | +0.17 / +0.79 | — | all 3 fixes merged-correct |
| K=3 `e3div` majority — exportable V9+CP | 25 | 7/3 | +3.10 | +0.95 / +2.15 | — | **< merge +5.96** |
| **merge control on the same 3 spectra** (`e3` / `e3div`) | — | — | **+0.88 / +5.96** | −0.34 / +3.97 | rank-1 27/46, 34/46 | merge ≥ vote |

### Defaults rejected

1. **"Several spectra must be wasted information, so vote them."** Rejected as the premise under test, not evidence. The control
   that decides it is the *same spectra through the production merge*: `e3` merged rank-1 27/46 = .587 vs vote 24/46 = .522;
   `e3div` 34/46 = .739 vs vote 33/46 = .717. Set-wise, the vote is right on lists the merge gets wrong **0 (`e3`) and 2
   (`e3div`)**, while the merge is right on 3 and 3 the vote gets wrong.
2. **"Majority is the natural rule."** At the r5 shape majority ≡ unanimity ≡ no-op. n=2 cannot express "≥2 of 3"; the only n=2
   rules that fire are disagreement tie-breaks, and they are the ones that score ≤ +0.25 with a half sign flip.
3. **"Price it on the K=3 mock."** Rejected unless the mock is priced against the merge on identical spectra. Priced against the
   *published* list, `e3div` looks like +6.23 units (~+0.012 board); priced against the merge it is **+0.26 on `e3div` and
   −1.26 on `e3`**. The mock's whole signal is spectrum choice/quality, which the deployed pipeline already consumes (hidden
   test: 3.03 spectra/molecule, 345/400 molecules with ≥2, 248 with ≥3).
4. **"Read the mock as deployment performance."** Rejected. The mock triples are extlib2 rows filtered to `n_peaks >= 5`;
   r5_spectra kept at most one row per adduct (`drop_duplicates("adduct")`), so the published list was built from 1.21
   spectra/molecule. That difference is exactly what the merge control removes.
5. **"Re-run the closed consensus idea, or the per-spectrum veto."** Rejected: `cespread` (unanimous per-spectrum veto) scored
   0.503 on the board (−0.008), `an_cons` is NO-GO, and `r6_agg` showed mean > median/trim/max/rankavg at τ 0.688. This report
   only adds the *merge control* those three lacked.
6. **"Use Gaussian jitter as the null."** Rejected as the only control: at σ = row spread (~0.84) the votes still fire and still
   score (+1.51 mean on `e3div`, p95 +3.36) because the perturbation degrades rather than destroys the signal — it is a
   dose–response, not a null. The matched null here is a **label shuffle** (permute candidate labels independently inside each
   spectrum's score row: same distributions, same per-spectrum argmax spread, agreement destroyed).
7. **"Use `frag_rescore` or the V69/web1208/r8 prices."** Rejected: `frag_rescore` is untrained (not an instrument), and the
   neural finals trained on v69/web1208/r8. Only the 116 leak-free r5 keys entered any price.

### Measurement

- **Universe.** `r5_clean150.parquet` ∩ `research/r1213/ft/hold_keys.txt` = 116 lists, 140 spectra, 92 singletons / 24 pairs;
  105 `[M+H]+`, 35 `[M−H]−`; truth InChIKey14 not in `data/train.parquet`. Truth ranks: absent in 58, rank 1 in 31, rank 2 in 7.
- **Instrument.** One production `r5_score._score_block` call per (molecule, spectrum), candidates = the established r5 base
  top-25 (neural z-sum .48/.22/.16/.14 + .25·z(pop)). Validated: for the 92 single-spectrum molecules the per-spectrum scores
  reproduce the molecule-level pack **exactly** (max |Δ| 1.3e-7, V9 7e-8, CP 0, V11 8e-7, sanpier 0); for the 22 scoreable
  pairs the mean of the two per-spectrum rows vs the pack gives median r = 1.000/1.000/0.995/0.979 (V10/V9/CP/V11). So the vote
  operates on the shipped math, not on a stand-in.
- **Per-spectrum accuracy.** A single spectrum's fused argmax names truth **33/140 = .236** (r5), .239 (`e3`), .258 (`e3div`);
  the published list's rank 1 is truth .267/.307/.307, and the merge over 3 spectra is .587/.739. Merging is the best
  single-spectrum-combining estimator measured here; no subset vote beats it (V9-only +2.86, V9+CP +3.10, V10+V9 +3.63 on
  `e3div` — all below the merge's +5.96).
- **r5 pairs.** 9/24 unanimous, and all 9 agree on the base leader → the vote cannot move them. 15/24 disagree; the base leader
  is truth in 13/17 truth-present pairs and the vote winner is also 13/17. In 4/24 pairs the base leader is nobody's argmax.
  Oracle over the 15 disagreements: +1.75 units (3 of 15 challenger argmaxes are truth).
- **Deployment mock.** For the 88 keys with ≥3 distinct extlib2 spectra (28 keys cannot be mocked): `e3` = the triple whose mean
  pairwise cosine is closest to the hidden within-molecule median 0.640 (hidden mean 0.518, q10 .025, q90 .885; extlib2 all-pairs
  median 0.361); `e3div` = the least-similar triple (mean pair cos 0.240, stress). Same candidates and truth as the published
  list, so only the scoring path changes.
- **Controls.** 200 Gaussian-jitter draws per mock (σ = mean row spread, δ fitted on the fit half) **and** 400 label-shuffle
  draws. `e3div` majority: real +6.23, jitter mean +1.51 (p95 +3.36), shuffle mean −1.83 (p95 −0.00). `e3` unanimity: real
  +1.63, shuffle p95 +0.50. The shuffle null is the fire-matched one; the jitter is reported because the brief asks for it.
- **Board scale.** From `t12_tie.md`: 1 public rank-1 flip = ±0.004 over ~125 public lists; r2b's +2.00 units ↔ +0.004 on the
  board, i.e. ~0.002 board per unit.

### Idea 1 — per-spectrum plurality vote as a new cell-41 arm (REJECTED, 0 reach on r5, below the merge on both mocks)

**Exact change on `kaggle/p531wcap/casmi26-p531wcap.ipynb`.**
(a) Cell 37 (the compressed e160 body; decompress with the cell's own `base64/lzma` prefix). **V9** is the only scorer whose
loop is already per spectrum (`for _spl ...: ... _sc9_tot[_ci] += _c75`); initialise `_v9sp = {}` beside `_v9_out = {}` and
inside that `_spl` loop append the per-spectrum vector:
`_v9sp.setdefault(_mid, []).append(_ig_np.array(_c75, dtype=_ig_np.float64).copy())`. **CP** likewise (`_sccp += float(_wq4[_bi]) * _scc`): append
the unweighted `_scc` into `_cpsp`. Add `_v9sp`/`_cpsp` to the existing
`globals()['_C2_E160_STATE'] = dict(filter(...))` tuple in the cell's `finally`. V10 and V11 have no per-spectrum value to export
(grouped mean / 4-spectrum slate), so this arm can only use V9+CP.
(b) Cell 41: a new `arm='d'` in `_c2_neural` — per-spectrum z over the top-25 on V9/CP (weights renormalised .22/.16), per-spectrum
argmax, plurality winner with ≥2 votes and `votes > leader_votes`; same `_C2_LIB_GUARD = 0.825`, same `C2_START_MAX_H` /
`_C2Abort` guards, no fire → list unchanged, cap by agreed margin as arms a/b.
**Price.** r5 clean: **0 fires, 0.00 units** — no reach, unpriceable. Mock, exportable V9+CP: `e3div` +3.10 (25 fires, 7/3,
+0.95/+2.15) vs **merge +5.96 on the identical spectra**; `e3` −0.58. The 4-model vote is +6.23 on `e3div` but needs edits
inside the V10 and V11 loops, and the merge still wins `e3` (+0.88 vs −0.38).
**Risk.** Requires editing and re-compressing a 54 KB e160 cell (the export cannot be done from the `finally` block alone: the
V9/CP per-spectrum vectors are local to the loops). A 2-of-3 vote is a strictly noisier estimator of the quantity the merge
already computes — 33/46 vs 34/46 rank-1 on `e3div`, 24/46 vs 27/46 on `e3` — so the upside is noise and the downside is a
broken cell on the last submission day.

### Idea 2 — unanimity + margin gate, n ≥ 3 only (REJECTED, incremental ≤ 0)

**Exact change.** Same export and arm as Idea 1, but fire only when **all** spectra name the same non-leader candidate,
`min_marg >= 1.0` z-units, and the molecule has ≥3 exported spectra.
**Price.** r5 clean: 0 fires (unanimity on a non-leader never occurs in the 24 pairs; the 9 unanimous pairs agree on the
leader). Mock `e3`, exportable V9+CP: 9 fires, 3 fix / 2 hurt, **+0.96 units** (+0.17/+0.79) — and **all three fixes are lists
the merged scorer already ranks first**, so the increment over the shipped merge is ≤ 0. `e3div`: 0 fires. With the 4-model
instrument it is 8 fires, 2 fix / 0 hurt, +1.63 — again both fixes merged-correct.
**Risk.** The only positive number in this task sits on 8–9 fires of a non-mandated bench, and every fix it produces is already
taken by the merge. Shipping it would add a compressed-cell edit for an increment that is exactly zero at every point measured.

### What this closes, and what would reopen it

- Closed: per-spectrum **max-vote/plurality/unanimity** as a rank-1 lever (0 reach on r5, ≤ merge on both K=3 mocks);
  spectrum-disagreement **tie-breaks** (`conf_best` +0.25 sign-split, `peak_best` −2.00); the "more spectra = more information
  left on the table" framing. Together with `cespread` (veto, 0.503 = −0.008), `an_cons`, `r6_agg` (mean is the best
  aggregator) and `t12_tie` (the r2b/cap family is exhausted) the aggregation family is now measured from three directions and
  all three say the merge is not the lossy step.
- Reopen only if the per-spectrum instrument becomes **decorrelated** from the merged one. At 3 spectra the collapse costs 0–1
  rank-1 list in 46; a lever would need that gap ≥3 lists. The one real number found here — merged on 3 diverse extlib2
  spectra = .739 vs the published list = .587 on the same 46 keys — is a statement about **which spectra the bench kept**
  (r5_spectra keeps one per adduct), not about the aggregator, and the hidden pipeline already feeds all 3.03 spectra/molecule.

### Exactly what is missing / proxied

- `library_max` and `frozen_candidate_evidence.parquet` are absent for r5, so the 0.825 guard is **open** in every price; the
  fire counts are not production fire counts.
- The K=3 mocks are built from extlib2 rows, not from hidden-test rows; their within-molecule similarity is matched to the
  hidden median on `e3` and deliberately stressed on `e3div`, but the spectra are library-quality (n_peaks ≥ 5). That is why
  both merged and voted rank-1 land at .52–.74 while the same published lists score .307 on the 88-key subset: the mock moves
  the *inputs*, and neither mock is a board forecast.
- 28 of the 116 keys have <3 distinct extlib2 spectra and are absent from both mocks; the mock therefore covers 76% of the bench.
- The instrument is per-spectrum `_score_block`, i.e. V11 is off-design as a voter (a one-spectrum slate) and V10/V9 grouping
  degenerates to the single spectrum. The production per-spectrum export in Idea 1 would use the e160 loops' own per-spectrum
  values, which this offline instrument approximates but does not equal.

Reproduce:
`py -3 analysis/deepseek/work/t13m_score.py --workers 3 --threads 4 --out t13m_spec_r5` (140 spectra),
`py -3 analysis/deepseek/work/t13m_ext3.py` (88 keys -> `e3`/`e3div` triples),
`py -3 analysis/deepseek/work/t13m_score_ext.py --workers 3 --threads 4` (528 mock spectra),
`py -3 analysis/deepseek/work/t13m_score_merge.py --workers 3 --threads 4` (merge control, 176 merged calls),
then `t13m_price.py` (`--pack t13m_spec_ext3.pkl --set e3|e3div`), `t13m_mergecmp.py`, `t13m_null.py`, `t13m_subsets.py`,
`t13m_pairdiag.py`, `t13m_valid.py`; raw results in `work/t13m_spec_r5.pkl`, `work/t13m_spec_ext3.pkl`,
`work/t13m_merge_ext3.pkl`, `work/t13m_price_r5b.json`, `work/t13m_price_e3.json`, `work/t13m_price_e3div.json`,
`work/t13m_merge_cmp.json`, `work/t13m_null.json`, `work/t13m_subsets.json`, `work/t13m_alt.json`.
