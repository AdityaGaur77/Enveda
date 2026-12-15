# AN-FRAG — do shared-peak substructures beat whole-molecule Tanimoto in analog voting?

## Verdict

**NO-GO.** Weighting the five deployed analogue anchors by *which shared MS2 peaks their substructures explain*, and
scoring tier candidates by `HasSubstructMatch` against those pieces, is **clearly worse than the deployed
whole-molecule Tanimoto vote** at the deployed operating point — warm (89/100 queries with anchors) **0.1286 vs
0.2591 mrr5** for the pure fragment arm, and the best blended variant (`hybrid`, half Tanimoto + half explained-peak
containment) **0.2539 vs 0.2591** (paired-bootstrap Δ **−0.0052**, 95 % CI **−0.0316 … +0.0208**, p(Δ≤0)=0.66).
Cold (68/100 queries with anchors) is the same story with no rescue: pure fragment **0.0367 vs 0.0966**, `hybrid`
**0.0739 vs 0.0966** (Δ **−0.0227**, CI **−0.0438 … −0.0039**).

The only variant that is statistically indistinguishable from the deployed arm is the confidence-weighted whole-molecule
vote (`gate`, **0.2527** warm / **0.0953** cold, both CIs straddling 0) — i.e. "trust an anchor in proportion to how much
of its shared signal the pieces explain" changes nothing, because the confidence is high for almost every anchor
(explained share **0.68 median** warm, **0.47 mean** cold).

So the gate is not met: no fragment variant beats the deployed arm with a 95 % CI excluding 0 warm **and** stays
positive cold. No patched notebook is shipped.

---

## 1. What was measured

Exactly the deployed retrieval, replayed on the 100-molecule `big_depth` bench through the frozen
`analysis/deepseek/analog_bench.py` loader/model/fusion/metrics/bootstrap, with one new arm block
(`analysis/deepseek/an_frag_bench.py`):

* recommendations = the deployed neighbours (`analog_deployed_neighbors.parquet`, `KEEP=5`, truth excluded by raw and
  canonical InChIKey-14), with their deployed modified-cosine weights `cos**4`;
* each anchor's spectrum is the **deployed consensus library spectrum** rebuilt locally
  (`an_frag_anchors.py`, same `load_library`, so the stored `modcos` is reproduced exactly: median |Δ| = 0.0, p95 = 0.0,
  n = 426 warm / 226 cold);
* the query spectrum is the deployed consensus spectrum for the query group (`build_spectra`), per adduct.

Both scenarios reuse the frozen benchmark setup from `an_cold.md`:

| scenario | anchors (rows / queries) | library | control `rank_m5_amean` | reference file |
|---|---|---|---|---|
| warm | 426 / 89 | full train, 2,539,608 rows | **0.25908** (Δ +0.24558) | `analog_deployed_w4.json` |
| cold | 226 / 68 | `train_no_enveda.parquet` (no enveda-180 rows) | **0.09658** (Δ +0.08308) | `an_cold_enveda.json` |

The warm control reproduces the deployed headline **to the last digit** (0.25908), and the cold control reproduces
0.09658, so the new arms are compared on the same footing as `analog.md` / `an_cold.md`. Comparisons below are at the
deployed operating point — grid slot **m5**, the column whose control value equals the two reference files — with the
whole λ grid (0.1, 0.2, 0.3, 0.5, 0.75) also reported.

Cost on this laptop: warm **372 s wall @ 4 workers** for the 100 tasks (the library load inside the frozen bench
dominates; the fragment stage adds ~2–4 s/task), plus a separate ≈220 s anchor rebuild. Cold **288 s** (and a ≈70 s
anchor rebuild).

## 2. The fragment arm

Per anchor `j` (structure `S_j`, precursor `P_j`, adduct sign, weight `sv_j = modcos_j^4`):

1. **Shared peaks.** Take the query's deployed consensus spectrum for that adduct, shift it by `P_q − P_j` (the same
   precursor-delta move `modified_cosine` makes), and intersect with the anchor spectrum at **0.0101 Da**. Weight each
   shared peak by `amp_query · amp_anchor`; keep the **8 heaviest**.
2. **Explaining pieces.** Enumerate 1- and 2-single-bond cleavages of `S_j` (`FragmentOnBonds`, `addDummies=False`),
   keep pieces with **≥ 4 heavy atoms**. A shared peak at `m/z` is explained by a piece of neutral exact mass `m` when
   either hypothesis holds at ±0.02 Da and ±1 H:
   * **fragment ion** — `m ≈ m/z ∓ m_proton` (sign from the adduct);
   * **neutral loss** — `m ≈ P_j − m/z`.
   The largest matching piece wins each peak (no double counting).
3. **Candidate score.** `frac[i,j]` = share of anchor `j`'s explained shared intensity whose pieces candidate `i`
   contains (`HasSubstructMatch`, containment, on stereo-stripped molecules). Arms:

| arm | score |
|---|---|
| `amean` (deployed) | `Σ_j sv_j · Tanimoto(i, S_j) / Σ_j sv_j` |
| `frag_mean` | `Σ_j sv_j · frac[i,j] / Σ_j sv_j` |
| `frag_max` | `max_j sv_j · frac[i,j] / max_j sv_j` |
| `frag_cov` | as `frag_mean`, anchors weighted by `sv_j · conf_j` (`conf_j` = explained share of anchor `j`'s shared intensity) |
| `gate` | as `amean`, anchors weighted by `sv_j · conf_j` (trust only as far as the pieces explain) |
| `hybrid` | `Σ_j sv_j · (½ Tanimoto(i,S_j) + ½ frac[i,j]) / Σ_j sv_j` |

`amax`/`tmax` are the usual whole-molecule controls. All arms are z-scored over the ±10 ppm tier window (median 14,034
rows) and fused with the frozen model as `z_model + λ·z_arm`, exactly as `analog_bench.py` does.

Two design choices worth recording: candidates with **zero** Morgan overlap to an anchor are skipped for that anchor
(they cannot contain a piece of it), and Morgan-subset prefilters cannot be used — `FingerprintMol`'s subset test returns
False for genuine substructures, so the arm pays for `HasSubstructMatch` on ~6–45 k candidates per task. That is why the
run is 372 s rather than ~80 s.

## 3. Warm result

mrr5 over the 100 tasks (`1/(2r)` inside the top 5), paired bootstrap vs the deployed arm at the same λ
(4,000 resamples):

| arm | m5 | Δ vs deployed | 95 % CI | p(Δ≤0) | headline |
|---|---|---|---|---|---|
| `amean` (deployed) | **0.25908** | — | — | — | **0.09196** |
| `amax` | 0.24117 | −0.01792 | — | — | 0.08560 |
| `hybrid` | 0.25392 | −0.00517 | −0.0316 … +0.0208 | 0.662 | 0.09013 |
| `gate` | 0.25267 | −0.00642 | −0.0198 … +0.0029 | 0.880 | 0.08969 |
| `frag_cov` | 0.13242 | −0.12667 | −0.1714 … −0.0827 | 1.000 | 0.04700 |
| `frag_mean` | 0.12858 | −0.13050 | −0.1749 … −0.0864 | 1.000 | 0.04564 |
| `frag_max` | 0.12350 | −0.13558 | −0.1838 … −0.0888 | 1.000 | 0.04384 |

Per-task outcome of `hybrid` vs the deployed arm: **8 tasks better, 11 worse, 81 identical**. Of the 37 tasks where the
truth is outside the deployed top 5, the fragment view pulls it in on **4**. The best level the fragment family reaches
anywhere on the λ grid is `hybrid` at the deployed point (0.25392); pure fragment voting peaks at **0.1324** (`frag_cov`).

The λ sweep is the mechanism, not noise: fragment arms are *non-monotone* in λ — `frag_mean` reads 0.1068 / 0.1234 /
0.1282 / 0.1305 / 0.1286 — i.e. they carry a weak signal that saturates immediately, whereas `amean` keeps climbing
(0.0662 → 0.2591) as the model channel is diluted. At λ = 0.1 `frag_mean` *is* better than `amean` (0.1068 vs 0.0662,
CI +0.0115 … +0.0709), but at that λ both arms are 2–4× below the deployed level, so it is not a usable operating point.

## 4. Cold result

Same bench, anchors rebuilt from the library with every enveda-180 row removed (`cold` definition of `an_cold.md`):

| arm | m5 | Δ vs deployed | 95 % CI | p(Δ≤0) | headline |
|---|---|---|---|---|---|
| `amean` (deployed) | **0.09658** | — | — | — | **0.03428** |
| `gate` | 0.09533 | −0.00125 | −0.0104 … +0.0075 | 0.611 | 0.03384 |
| `amax` | 0.08975 | −0.00683 | — | — | 0.03186 |
| `hybrid` | 0.07392 | −0.02267 | −0.0438 … −0.0039 | 0.992 | 0.02624 |
| `frag_cov` | 0.04833 | −0.04825 | −0.0808 … −0.0191 | 1.000 | 0.01716 |
| `frag_mean` | 0.03667 | −0.05992 | −0.0918 … −0.0322 | 1.000 | 0.01302 |
| `frag_max` | 0.03542 | −0.06117 | −0.0937 … −0.0327 | 1.000 | 0.01257 |

Cold has fewer anchors (2.26/task vs 4.26) and lower explanation coverage (mean explained share 0.47 vs 0.61), so the
fragment view has less to work with and `hybrid` is now *significantly worse* than the deployed arm. There is no cold
regime in which the fragment view wins: it is not that cold anchors explain less, it is that containment is a worse
analogue score.

## 5. Why it fails

* **The fragment vote discards most of the molecule.** A candidate scores by containing a handful of 4–20-atom pieces
  of an anchor; whole-molecule Tanimoto already gives that anchor credit for those pieces *plus* the context that
  distinguishes isomers and near-neighbours. Containment saturates: a large candidate contains every piece of every
  anchor, so the arm loses discrimination exactly where the tier is dense.
* **The explanation is not selective.** 88/100 warm tasks produce fragments, and on 73 tasks over half of the shared
  intensity is explained — median 0.68. But fragment-only mrr5 *falls* with explained share (0.21 at 0.2–0.4, 0.14 at
  0.6–0.8, 0.12 at >0.8), so the failure is not missing coverage; it is that the pieces are common substructures.
* **The confidence gate has nothing to gate.** `gate` ≈ `amean` within noise warm (−0.0064, CI −0.0198 … +0.0029) and
  cold (−0.0013), because `conf` is high for nearly all anchors. Reweighting by explained share cannot help when every
  anchor is equally well explained.
* **Neutral losses and 2-bond cuts did not rescue it.** The v1 arm (1-bond pieces, fragment ions only) peaked at
  `frag_mean` **0.1087** warm (λ = 0.5); adding the neutral-loss hypothesis and 2-bond cleavages moved it to **0.1286** —
  better, but still half of the deployed arm. The second run is the one reported here (`an_frag_warm2.json`).

## 6. Leak-free statement

* Anchors are the deployed neighbours, which exclude the query's own InChIKey-14 both raw and under the canonical
  (tautomer/stereo) re-key (`analog_deployed.py`, same as `analog_neighbors.py`); the truth row is never an anchor.
* The query's **structure** is never used — CASMI provides none. The fragment pieces come only from anchor structures;
  the query spectrum enters only to locate shared peaks, which is the query input the deployed pipeline already uses.
* Candidate scoring uses the frozen tier window (±10 ppm around the neutral mass) and the frozen model; nothing is fit
  on the 100 benchmark molecules — the λ grid is the same fixed grid `analog_bench.py` uses, and `amean` reproduces the
  deployed numbers exactly, which is the check that the replay is faithful.
* No web, no Kaggle, no submission, no push. Everything new is under `analysis/deepseek/`.

## 7. Reproduction

```bat
:: 1. anchor spectra (deployed consensus library spectrum per kept neighbour)
py -3.14 -X utf8 analysis\deepseek\an_frag_anchors.py ^
   --train analysis\deepseek\work\an_cold\train_no_enveda.parquet ^
   --nb an_cold_enveda_neighbors.parquet --out an_frag_anchors_cold.parquet
::    warm: default --train (full) --nb analog_deployed_neighbors.parquet --out an_frag_anchors_warm.parquet

:: 2. bench (100 tasks, 4 workers)
py -3.14 -X utf8 analysis\deepseek\an_frag_bench.py ^
   --nb an_cold_enveda_neighbors.parquet --anchors an_frag_anchors_cold.parquet ^
   --out an_frag_cold.json --workers 4
::    warm: --nb analog_deployed_neighbors.parquet --anchors an_frag_anchors_warm.parquet --out an_frag_warm.json

:: 3. tables / diagnostics
py -3.14 -X utf8 analysis\deepseek\an_frag_report.py an_frag_warm2.json an_frag_cold.json
py -3.14 -X utf8 analysis\deepseek\an_frag_diag2.py
```

Outputs: `work/an_frag_warm2.json`, `work/an_frag_cold.json`, `work/an_frag_report_warm2.out`,
`work/an_frag_report_cold.out`, `work/an_frag_diag2.out`, `work/an_frag_anchors_warm.parquet`,
`work/an_frag_anchors_cold.parquet`.

## 8. Files

* `analysis/deepseek/an_frag_bench.py` — bench with the fragment arms (frozen bench/model/fusion imported from
  `analog_bench.py`); validates the reconstructed anchor spectra against the stored `modcos` before scoring.
* `analysis/deepseek/an_frag_anchors.py` — rebuilds the deployed library and dumps the per-neighbour consensus spectrum;
  also exposes the notebook's `build_spectra` / `modified_cosine`.
* `analysis/deepseek/an_frag_report.py`, `an_frag_diag.py`, `an_frag_diag2.py`, `an_frag_nums.py`, `an_frag_check.py` —
  tables, λ sweep, per-task win/loss, explained-share buckets.
* This file. No other path changed; nothing committed or pushed.

**Bottom line:** shared-peak substructure containment is a real signal (it beats the model alone, and it beats the
deployed arm when the analogue channel is nearly switched off) but it is strictly weaker than whole-molecule Tanimoto at
the deployed weight, warm and cold. The deployed `amean` arm stays.
