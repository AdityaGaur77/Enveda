# AN-RET — does a multi-measure re-rank of the retrieved neighbours beat modified cosine?

## Verdict

**NO-GO.** Re-ranking the retrieved candidate pool by spectral entropy, neutral-loss cosine, peak-count overlap — alone or
averaged with modified cosine — never recovers the deployed ordering at the deployed weight. The pre-registered primary
(`mix4`: mean z-score of all four measures) scores **0.24658 warm vs 0.25908** for the control (paired-bootstrap Δ
**−0.0125**, 95 % CI **−0.0379 … +0.0112**, p(Δ≤0)=0.84) and **0.09117 cold vs 0.09658** (Δ **−0.0054**, CI
**−0.0269 … +0.0150**). No arm beats the control with a CI excluding 0 in either scenario.

The best arm anywhere is the weighted blend `mixwd` (0.55 cos + 0.15 each of the other three, restricted to the deployed
pool): warm **0.25942 vs 0.25908** (Δ **+0.0003**, CI **−0.0123 … +0.0127**) — a tie to three decimals. Its cold
counterpart is +0.0039. The only arm with a nominally positive cold effect is the same blend on the wide pool
(`mixw`, cold **0.11342 vs 0.09658**, Δ **+0.0168**, CI **−0.0051 … +0.0416**, p=0.071), but its warm value is
*negative* (0.25733, CI −0.0212 … +0.0164) and it is one of 30 arm × scenario cells, so it is not evidence of a
win under the pre-registered gate.

The diagnostic that matters: an oracle picking the best-Tanimoto five from the **same** pool reaches **0.35058 warm** and
**0.19183 cold** — +0.0915 and +0.0953 over the control (both CIs far from 0). The retrieved pool therefore contains
much better anchor sets than modified cosine finds; these four spectral measures simply do not identify them. Retrieval
recall is not the bottleneck, re-ranking signal is.

So the gate is not met and no patched notebook is shipped.

---

## 1. What was measured

Exactly the deployed retrieval, replayed locally and then re-ranked, scored through the frozen
`analysis/deepseek/analog_bench.py` loader/model/fusion/metrics/bootstrap:

* **Pool** (`an_ret_candidates.py`): the notebook's `load_library` + `build_spectra` + `library_raw_edges` at
  **τ = 0.15** (a strict superset of the deployed τ = 0.6) and `top_m = 100` per adduct, collapsed like
  `select_library_edges` to one row per (query, structure), the query's own structure dropped (raw InChIKey-14 **and**
  canonical tautomer key), top 100 by modified cosine kept. Warm: 8,507 candidate rows / 91 queries (median **99**
  per query, 9 queries retrieve nothing); cold: 8,234 / 90 (median 99, 10 empty). The deployed τ ≥ 0.6 subset is
  flagged `strict`: warm 2,635 rows / 89 queries (median 22), cold 514 / 68 (median 3.5).
* **Re-rank** (`an_ret_bench.py`): each arm picks its **5** anchors from that pool, every anchor keeps the deployed
  vote weight `modcos**4`, the vote is z-scored over the ±10 ppm tier window and fused with the frozen model as
  `z_model + λ·z_arm` on the fixed grid (0.1, 0.2, 0.3, 0.5, 0.75), exactly as the deployed bench does.
* **Control** = top 5 by modified cosine within the deployed τ ≥ 0.6 pool (`cosd`). Because the τ = 0.15 pool is a
  superset of the deployed one, its top-5-by-cos *is* the deployed neighbour list: the replay reproduces the deployed
  anchors with **0 mismatched, 0 missing** of 426 warm / 226 cold rows.

| scenario | pool rows / queries | strict rows / queries | control `rank_m5_cosd` | reference file |
|---|---|---|---|---|
| warm | 8,507 / 91 | 2,635 / 89 | **0.25908** | `analog_deployed_w4.json` |
| cold | 8,234 / 90 | 514 / 68 | **0.09658** | `an_cold_enveda.json` |

Both controls reproduce the deployed headline to the last digit, so every arm is compared on the same footing as
`analog.md` / `an_cold.md`. Comparisons are at the deployed operating point — grid slot **m5**, the column whose control
value equals the two reference files; the full λ sweep is reported below.

## 2. The four measures

Per (query spectrum, library structure) pair, on the same peak lists the deployed `modified_cosine` uses:

| feature | definition |
|---|---|
| `modcos` | deployed modified cosine (precursor-shift matching, 0.0101 Da, sqrt-intensity amps) |
| `ent` | spectral entropy similarity: merged-spectrum entropy on 1 %-cleaned linear intensities, `1 − (2·H_mix − H_a − H_b)/ln 4` |
| `nl` | neutral-loss cosine: cosine after mapping both spectra onto the `precursor − m/z` axis |
| `jac` | peak-count overlap: Jaccard of occupied 0.01 Da bins |

They are not copies of each other (pool-wide Pearson): warm `modcos`↔`ent` **0.48**, ↔`jac` 0.25, ↔`nl` **−0.01**;
cold 0.41 / 0.23 / 0.05. In particular the neutral-loss axis is near-orthogonal to modified cosine — and it is the
*worst* arm by a wide margin, so orthogonality here buys nothing.

Arms (`z` = z-score of the feature over the query's pool):

| arm | rule |
|---|---|
| `cosd` (control) | top 5 by `modcos` among `modcos ≥ 0.6` |
| `ent`, `nl`, `jac` | top 5 by that measure |
| `cos_ent`, `cos_nl`, `ent_nl` | ½ z(a) + ½ z(b) |
| `mix3` | mean of z(`cos`), z(`ent`), z(`nl`) |
| `mix4` | mean of z(`cos`), z(`ent`), z(`nl`), z(`jac`) — **pre-registered primary** |
| `mixw` | 0.55 z(`cos`) + 0.15 z(`ent`) + 0.15 z(`nl`) + 0.15 z(`jac`) |
| `*d` | the same rule restricted to the deployed `modcos ≥ 0.6` pool (`entd`, `nld`, `mix3d`, `mix4d`, `mixwd`) |

`orc` picks the five pool members with the highest Morgan Tanimoto to the truth. It uses the answer key and is a
**ceiling diagnostic only** — never a candidate patch.

## 3. Warm result

mrr5 over the 100 tasks (`1/(2r)` inside the top 5), paired bootstrap vs `cosd` (4,000 resamples):

| arm | m5 | Δ vs control | 95 % CI | p(Δ≤0) | mean cos | Jaccard | headline |
|---|---|---|---|---|---|---|---|
| `cosd` (deployed) | **0.25908** | — | — | — | 0.80 | 1.00 | **0.09196** |
| `mixwd` | 0.25942 | +0.00033 | −0.0123 … +0.0127 | 0.485 | 0.79 | 0.79 | 0.09208 |
| `mix4d` | 0.25842 | −0.00067 | −0.0257 … +0.0245 | 0.517 | 0.78 | 0.61 | 0.09173 |
| `mixw` | 0.25733 | −0.00175 | −0.0212 … +0.0164 | 0.559 | 0.78 | 0.63 | 0.09134 |
| `mix3d` | 0.25700 | −0.00208 | −0.0207 … +0.0133 | 0.577 | 0.78 | 0.63 | 0.09122 |
| `mix4` (**primary**) | 0.24658 | −0.01250 | −0.0379 … +0.0112 | 0.838 | 0.74 | 0.45 | 0.08753 |
| `mix3` | 0.23842 | −0.02067 | −0.0461 … +0.0017 | 0.966 | 0.74 | 0.44 | 0.08463 |
| `cos_ent` | 0.23692 | −0.02217 | −0.0493 … +0.0019 | 0.962 | 0.75 | 0.46 | 0.08410 |
| `jac` | 0.23008 | −0.02900 | −0.0644 … +0.0038 | 0.958 | 0.68 | 0.30 | 0.08167 |
| `ent` | 0.21825 | −0.04083 | −0.0741 … −0.0101 | 0.995 | 0.70 | 0.29 | 0.07747 |
| `entd` | 0.21700 | −0.04208 | −0.0725 … −0.0133 | 0.997 | 0.74 | 0.43 | 0.07703 |
| `cos_nl` | 0.20783 | −0.05125 | −0.0818 … −0.0241 | 1.000 | 0.69 | 0.32 | 0.07377 |
| `ent_nl` | 0.20283 | −0.05625 | −0.0903 … −0.0247 | 1.000 | 0.66 | 0.26 | 0.07200 |
| `nld` | 0.15350 | −0.10558 | −0.1468 … −0.0640 | 1.000 | 0.70 | 0.34 | 0.05449 |
| `nl` | 0.09475 | −0.16433 | −0.2106 … −0.1202 | 1.000 | 0.58 | 0.16 | 0.03363 |
| `orc` (ceiling) | 0.35058 | +0.09150 | +0.0615 … +0.1258 | 0.000 | 0.70 | 0.26 | 0.12444 |

Per task, `mix4` is better on 9, worse on 10, identical on 81; `mixwd` 5 / 6 / 89. Re-ranking changes the anchor set on
73 % of tasks (`mixw`) but almost only permutes anchors of similar quality — mean Tanimoto of the selected five is
0.336 (`mixw`) vs 0.340 (control), while the pool's best member averages **0.535**.

The λ sweep shows why nothing wins: every measure-only arm is monotone *increasing* in λ and saturates well below the
control — `mix4` reads 0.0638 / 0.1576 / 0.1908 / 0.2308 / 0.2466 where `cosd` reads 0.0662 / 0.1561 / 0.2016 / 0.2352 /
0.2591. Only at λ = 0.1 does any arm edge the control (`mix3d` 0.0703 vs 0.0662), and at that λ both are four times
below the deployed level, so it is not a usable operating point. There is no λ at which a re-ranked arm beats the
control by more than noise.

## 4. Cold result

Same bench, library with every `enveda-180` row removed (`cold` definition of `an_cold.md`):

| arm | m5 | Δ vs control | 95 % CI | p(Δ≤0) | headline |
|---|---|---|---|---|---|
| `cosd` (deployed) | **0.09658** | — | — | — | **0.03428** |
| `mixw` | 0.11342 | +0.01683 | −0.0051 … +0.0416 | 0.071 | 0.04026 |
| `mix4d` | 0.10517 | +0.00858 | −0.0043 … +0.0257 | 0.124 | 0.03733 |
| `mix3d` / `mixwd` | 0.10050 | +0.00392 | −0.0063 … +0.0170 | 0.272 | 0.03567 |
| `nld` | 0.09283 | −0.00375 | −0.0235 … +0.0139 | 0.644 | 0.03295 |
| `mix4` (**primary**) | 0.09117 | −0.00542 | −0.0269 … +0.0150 | 0.690 | 0.03236 |
| `mix3` | 0.09050 | −0.00608 | −0.0312 … +0.0179 | 0.687 | 0.03212 |
| `entd` | 0.08367 | −0.01292 | −0.0300 … −0.0000 | 0.980 | 0.02970 |
| `cos_ent` | 0.08083 | −0.01575 | −0.0377 … +0.0047 | 0.932 | 0.02869 |
| `cos_nl` | 0.07933 | −0.01725 | −0.0406 … +0.0055 | 0.930 | 0.02816 |
| `jac` | 0.06658 | −0.03000 | −0.0598 … −0.0027 | 0.983 | 0.02363 |
| `ent_nl` | 0.05550 | −0.04108 | −0.0733 … −0.0099 | 0.997 | 0.01970 |
| `ent` | 0.04667 | −0.04992 | −0.0780 … −0.0254 | 1.000 | 0.01656 |
| `nl` | 0.00667 | −0.08992 | −0.1288 … −0.0539 | 1.000 | 0.00237 |
| `orc` (ceiling) | 0.19183 | +0.09525 | +0.0647 … +0.1271 | 0.000 | 0.06809 |

Cold is where a re-rank *should* help — the strict pool is only 3.5 candidates wide, so arms that enlarge the effective
anchor set have room (`mixw` pulls in 10 tasks that improve and 7 that worsen). But the improvement is 0.017 mrr5
(CI −0.0051 … +0.0416) on one arm, while the warm side is null/negative and the primary is negative in both. The
deployed arm is not displaced.

Note the strict-pool arms barely move anything cold either (Jaccard 0.81–0.91 vs control; `mix4d` changes only 6 of
100 tasks) — with a median of 3.5 candidates above τ = 0.6 there is almost nothing to reorder, which is why the wide
pool was the pre-registered primary test.

## 5. What the ceiling says

| scenario | pool best Tanimoto (mean) | selected five (control) | selected five (`mixw`) | oracle mrr5 |
|---|---|---|---|---|
| warm | 0.535 | 0.340 | 0.336 | **0.35058** (+0.0915) |
| cold | 0.378 | 0.248 | 0.201 | **0.19183** (+0.0953) |

The pool routinely contains near-isomer-grade candidates that the deployed ordering ranks out of the top five. Picking
them by truth Tanimoto nearly doubles mrr5. So the failure is squarely in the ranking signal, and it is not specific to
modified cosine: entropy similarity correlates 0.48 / 0.41 with it and is worse; peak-count overlap is the best of the
three new features on its own (0.23008 warm) and still 0.029 short; neutral-loss cosine is useless here. Averaging
several mediocre and partly orthogonal views of the same spectrum does not recover information that none of them
contains — they all say "similar spectrum", and the truth is separated from the harmful isomer by things the spectrum
does not show (or shows in peaks the deployed cleaning/shift already discards).

## 6. Cost

* Feature extraction: **0.33 ms per candidate** (warm), **0.29 ms** (cold) — 2.8 s / 2.4 s in total, ≈ **31 ms per query**.
  Negligible against the retrieval itself.
* Pool build, 100 queries, single process: warm **259 s** (of which the library build is 188 s), cold **95 s** (32 s
  library). One-off, and the deployed pipeline already pays the same library cost.
* Bench, 100 tasks @ 4 workers: warm **139 s**, cold **137 s** (mean model encode 3.86 s/task, max 7.85 s). Cheaper than
  the AN-FRAG bench (372 s / 288 s) because the per-anchor spectra are not re-compared here.
* A patched notebook would add the same ~30 ms/query to the retrieval path — affordable, but pointless without a
  ranking gain.

## 7. Leak-free statement

* The query's own structure is removed from the pool both raw (InChIKey-14) and under the canonical tautomer/stereo
  re-key, the same rule `analog_deployed.py` uses. Warm: 91 truth rows dropped. Cold: the library is
  `train_no_enveda.parquet`, so the truth is absent by construction (1 incidental collision dropped).
* The query **structure** is never used — CASMI provides none; it enters only as the query spectrum, which the deployed
  pipeline already consumes.
* Nothing is fit on the 100 benchmark molecules: the λ grid and the arm weights (0.5/0.5, 1/3, 1/4, 0.55/0.15) are fixed
  constants written down before the run, and the control reproduces the deployed numbers exactly, which is the check
  that the replay is faithful.
* The only truth-dependent arm is `orc`, and it is a ceiling diagnostic, never a candidate patch.
* No web, no Kaggle, no submission, no push. Everything new is under `analysis/deepseek/`.

## 8. Reproduction

```bat
:: 1. retrieved pool + the four measures (τ = 0.15 superset, deployed τ = 0.6 subset flagged `strict`)
py -3.14 -X utf8 analysis\deepseek\an_ret_candidates.py ^
   --train data/train.parquet --out an_ret_candidates_warm.parquet --nb analog_deployed_neighbors.parquet
py -3.14 -X utf8 analysis\deepseek\an_ret_candidates.py ^
   --train analysis\deepseek\work\an_cold\train_no_enveda.parquet ^
   --out an_ret_candidates_cold.parquet --nb an_cold_enveda_neighbors.parquet

:: 2. re-rank + frozen bench (100 tasks, 4 workers); each run scores the wide and the deployed pool
py -3.14 -X utf8 analysis\deepseek\an_ret_bench.py ^
   --cand an_ret_candidates_warm.parquet --scenario warm --out an_ret_warm_wide.json --workers 4
py -3.14 -X utf8 analysis\deepseek\an_ret_bench.py ^
   --cand an_ret_candidates_cold.parquet --scenario cold --out an_ret_cold_wide.json --workers 4

:: 3. tables
py -3.14 -X utf8 analysis\deepseek\an_ret_report.py an_ret_warm_wide.json an_ret_cold_wide.json
py -3.14 -X utf8 analysis\deepseek\an_ret_pertask.py
```

Outputs: `work/an_ret_candidates_warm.parquet`, `work/an_ret_candidates_cold.parquet`,
`work/an_ret_warm_wide.json`, `work/an_ret_cold_wide.json`, `work/an_ret_report_warm.txt`,
`work/an_ret_report_cold.txt`, `work/an_ret_cand_warm.out`, `work/an_ret_cand_cold.out`,
`work/an_ret_bench_warm.out`, `work/an_ret_bench_cold.out`.

## 9. Files

* `analysis/deepseek/an_ret_candidates.py` — replays the deployed retrieval at τ = 0.15, drops the truth, computes
  `ent` / `nl` / `jac`, flags the deployed pool, and self-checks against the reference neighbour parquet.
* `analysis/deepseek/an_ret_bench.py` — pool re-rank + frozen bench scoring, per-arm diagnostics, paired bootstrap,
  oracle ceiling; `_z`/`_rank`/`metrics`/`boot` are imported from `analog_bench.py`.
* `analysis/deepseek/an_ret_report.py`, `an_ret_pertask.py`, `an_ret_checkcand.py`, `an_ret_selftest.py`,
  `an_ret_picktest.py`, `an_ret_peek.py` — tables, per-task win/loss, pool sanity, measure self-tests, arm sanity.
* This file. No other path changed; nothing committed or pushed.

**Bottom line:** the retrieved pool is not the limit — an oracle on the same pool doubles mrr5 — but none of the four
spectral measures, nor any fixed blend of them, ranks that pool better than modified cosine. The deployed `cosd`
ordering stays; the next attempt should attack the ranking signal (or the anchor set generation), not the choice of
spectral similarity.
