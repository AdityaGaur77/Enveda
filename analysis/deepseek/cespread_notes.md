# Per-spectrum disagreement as a rank-1 veto

`analysis/deepseek/` · 2026-11-29 · read-only on `data/`; no Kaggle calls. Cell: `kaggle/p500/cespread_cell.py`
(built — see §4 for why this one cleared the gate that stopped `adduct1`).

**Verdict: worth building, but only in the strict form, and the expected gain is small.** The hypothesis as stated —
*rank 1 wins the average but loses to rank 2 on a majority of individual spectra* — is a coin flip on the pipeline's
own lists (+0.003 MRR, 90 % CI −0.008…+0.014 at 6 spectra; −0.001, CI −0.013…+0.012 at 3). The veto only pays when it
is unanimous and by a margin: *rank 2 wins **every** usable spectrum with a mean explained-intensity gap > 0.02* gives
**+0.0095** (6 spectra) / **+0.0110** (3 spectra), cluster-bootstrap 90 % CI **[+0.005, +0.014] / [+0.005, +0.016]**,
and it survives a shard-disjoint held-out split (+0.0071 and +0.0065 on the second half). It fires on 3.7-5.6 % of
molecules, and when it fires rank 1 is right only 17-20 % of the time against rank 2's 59-68 %.

---

## 1. What the notebook can compute per spectrum, cheaply, at the end of the run

The a511 stack averages every per-spectrum score before any rule sees it, and then locks ranks 1-2 so that no
downstream stage can revise the leader. Three per-spectrum quantities already exist inside the run:

| where | per-spectrum object | what is kept | cost to keep the per-spectrum view |
|---|---|---|---|
| `p2s_code/neural_scores.py` (called from cell 15, `score_final_lists`) | `cos = Z@M.T`, shape **(n_spectra × n_candidates)** and `combined = cos/T + w·fp` | `neural_cos = cos.mean(0)`, `neural_fp`, `neural_score = combined.mean(0)`, **`neural_std = combined.std(0)`**, `n_spectra` | free — `cos`/`combined` are in memory at line 60; a head-to-head vote is one extra line |
| cell 27, ExtLib2 overlay | `calc_cosine(q, ref)` for every (query spectrum × candidate library spectrum) inside the loop | `best_match = max over spectra`; a library hit at cos ≥ `TAU=0.78` **can be inserted at rank 1** (`new_smis = [match_smi, smis[0]] + rest`) | already per spectrum, but max-over-spectra, and only against library references |
| cell 31, FR 3-25 re-ranker | fragment-graph features aggregated over spectra | ranker inputs, **ranks 3-25 only** (ranks 1-2 locked) | n/a |
| `analysis/formula_eval/frag_rescore.py` (repo, not in a511) | `score_molecule([spectrum], cands)` — untrained MetFrag-lite, explained-intensity share | used in our v66 ranker as `f_fr_*` (mean/int/top10 features), ranks 3-25 | ~1-2 ms per spectrum-candidate, numba kernel |

So the cheapest deployable signal is **the neural cosine matrix that the run already builds and throws away**; the
cheapest *measurable* one — no GPU, no checkpoints, deterministic — is **frag_rescore, one score per spectrum**. This
job measures the second and ships it, because that is what can be validated offline.

Why this is not already covered: `NP_PROMO_MARGIN=None`, `PIN_OLD_LEADER=True`, FR 3-25, P5 3-25, APRIOR 2-25 — every
stage after the neural scorer treats ranks 1-2 as frozen. The leader is decided by a mean over spectra and is never
re-examined per spectrum (except by ExtLib, which needs an external reference spectrum and takes the max, not a vote).

---

## 2. Measurement

### 2a. Data

- **Lists**: the same 18 truth-labelled `work/out_*/rank_rows.parquet` runs (v62 sim0-2, v65 sim0-5, v66 sim0-5,
  v69 fair0-2) = **1,953 measured molecule-rows over 693 distinct structures**; candidates = the pipeline's own final
  ranks 1-3.
- **Spectra**: the truth structure's real spectra in `data/train.parquet` (`num_peaks ≥ 3`), **K = 6 and K = 3 per
  molecule**, sampled independently per run (two separate draws, so the two K settings are also a noise check).
  Test molecules carry 1-9 spectra (median 3), so K=3 is the deployment-like setting.
- **Score**: `frag_rescore` with its default config (w2=0.6, linear intensity, tol 0.005 Da, H shifts −2…+3, ≤2
  cleavages) — the MetFrag-lite the repo already uses; here scored **per spectrum**, not averaged.

Base rates (K=3 and K=6 identical, the lists are the same):

| quantity | value |
|---|---:|
| rank 1 is the truth | 0.527 |
| rank 2 is the truth | 0.290 |
| truth in ranks 1-2 | 0.817 |
| truth in ranks 1-3 | 0.918 |
| ranks 1-2 share a formula (isomers) | 0.946 |
| among rank-1 errors, rank 2 is the truth | 0.613 |

### 2b. Does the hypothesis hold?

`share` = fraction of usable spectra on which rank 2's explained-intensity share beats rank 1's; `gap` = mean of
`score(rank 2) − score(rank 1)` over the spectra. ΔMRR is the per-molecule contribution of swapping ranks 1↔2 in the
fired subset (each swap is worth ±0.5 RR), averaged over **all** 1,953 rows; CI = 4,000 cluster-bootstrap resamples
over the 693 structures.

| rule | K | fires | rank-1 right in fires | rank-2 right in fires | ΔMRR (all rows) | 90 % CI | p(>0) |
|---|---:|---:|---:|---:|---:|---|---:|
| **majority** share > 0.5 | 6 | 0.171 | 0.377 | 0.410 | **+0.0028** | −0.0082 … +0.0141 | 0.67 |
| **majority** share > 0.5 | 3 | 0.222 | 0.380 | 0.373 | **−0.0008** | −0.0125 … +0.0118 | 0.45 |
| 2/3 majority, gap > 0.02 | 6 | 0.085 | 0.309 | 0.491 | +0.0077 | +0.0002 … +0.0149 | 0.95 |
| 2/3 majority, gap > 0.02 | 3 | 0.098 | 0.319 | 0.476 | +0.0077 | −0.0003 … +0.0159 | 0.94 |
| 2/3 majority, gap > 0.05 | 6 | 0.056 | 0.294 | 0.596 | +0.0085 | +0.0020 … +0.0146 | 0.98 |
| 2/3 majority, gap > 0.05 | 3 | 0.069 | 0.341 | 0.474 | +0.0046 | −0.0023 … +0.0115 | 0.86 |
| **unanimous**, gap > 0 | 6 | 0.064 | 0.256 | 0.552 | +0.0095 | +0.0031 … +0.0159 | 0.99 |
| **unanimous**, gap > 0 | 3 | 0.100 | 0.282 | 0.462 | +0.0090 | +0.0008 … +0.0169 | 0.97 |
| **unanimous, gap > 0.02** | 6 | 0.037 | 0.167 | **0.681** | **+0.0095** | **+0.0049 … +0.0136** | **0.999** |
| **unanimous, gap > 0.02** | 3 | 0.056 | 0.200 | **0.591** | **+0.0110** | **+0.0054 … +0.0164** | **0.999** |
| unanimous, gap > 0.05 | 6 | 0.030 | 0.155 | 0.707 | +0.0082 | +0.0044 … +0.0120 | 1.00 |
| unanimous, gap > 0.05 | 3 | 0.042 | 0.222 | 0.617 | +0.0082 | +0.0031 … +0.0128 | 0.995 |
| **control**: mean gap > 0.05 only (no per-spectrum structure) | 6 | 0.076 | 0.345 | 0.486 | +0.0054 | −0.0021 … +0.0128 | 0.88 |
| **control**: same | 3 | 0.078 | 0.379 | 0.438 | +0.0023 | −0.0051 … +0.0100 | 0.69 |

Readings:

- **The literal hypothesis is not better than chance.** Plain majority fires on 17-22 % of molecules, and in that
  subset rank 1 is right 38 % of the time and rank 2 37-41 % — no edge. ΔMRR ≈ 0.
- **The vote has to be unanimous and by a margin.** At that point it is a precision-2/3 veto (rank 1 right 17-20 %,
  rank 2 right 59-68 %) and it gains ~+0.01 MRR, i.e. ~4 rank-1 fixes per 400 molecules.
- **The gain is not the mean score.** Comparing the mean explained-intensity difference alone at the same 0.05
  threshold gives +0.005/+0.002 with a CI that straddles zero; requiring every spectrum to agree is what carries it.
- **Two spectra are not enough** (n=2 rows: 41, fires 0 at gap > 0.02 — the condition is essentially never met, so
  the shipped rule requires ≥3 rather than gambling on a coin flip).

### 2c. Held-out split (rule chosen on shards 0-2, evaluated on 3-5 + the v69 fair runs)

Shards are disjoint molecule sets, so this is a real out-of-sample test of the threshold, not a re-split of rows:

| K | fire rate | ΔMRR shards 0-2 | ΔMRR shards 3-5 + fair | CI on the held-out half |
|---|---:|---:|---:|---|
| 6 | 3.7 % | +0.0116 | **+0.0071** | +0.0011 … +0.0125 |
| 3 | 5.6 % | +0.0150 | **+0.0065** | −0.0011 … +0.0136 |

Per run (K=3): 2-11 fires in each simulated shard (sim2 fires 11 in all three pipeline versions), 3 in fair0 and
fair1, 0 in fair2; ΔMRR is ≥ 0 in 16 of 18 runs and −0.0043 in the two runs that share the same molecule set
(v65-sim4, v66-sim4).

### 2d. Where the gain comes from, and the isomer question

- **Same-formula pairs (the 94.6 % case, and the class a mass check can never see)**: unanimous + gap > 0.02 fires on
  63/1,953 molecules (K=6) with rank 2 right 66.7 % vs rank 1 19.0 %, **+0.0077** CI [+0.0033, +0.0118]; K=3 fires
  86 with +0.0061 CI [+0.0010, +0.0110]. So the fragment vote *does* separate some isomers: equal formula means equal
  mass, but `frag_rescore` compares actual fragment sets, which differ between isomers.
- **Different-formula pairs** (105/1,953 = 5.4 %): the vote is nearly perfect (rank 1 right in 0/9 and 0/24 fires) but
  rare, +0.0018 / +0.0049.
- The two together are the shipped rule; neither class alone is as stable as both.

### 2e. Deployment surface and cost

- Test file: 55 molecules have 1 spectrum, 97 have 2, 99 have 3, 106 have 4, 24 have 5, 19 have 6+ (median 3). With
  `min_spec = 3` the rule covers **248/400 molecules** and abstains on the 152 that cannot support a vote.
- Expected fires: 5.6 % of the covered molecules at the K=3 rate ≈ **12-14 molecules per 400**.
- Cost: 1-2 ms per spectrum-candidate plus a one-off fragment enumeration per SMILES; 2 candidates × ~4 spectra × 400
  ≈ **30-60 s**, measured 4.5 s for the visible-400 shape where most lists carry one candidate.

### 2f. Counter-evidence (why this is a coin flip on any single submission)

- `HANDOFF.md` line 169: the Parallax **MetFrag-lite overlay** (`--physical`, which includes leader moves from
  fragment evidence) on our 0.470 base scored **0.470, −0.003, inside noise → no gain, keep off**. That stack is not
  a511, but it is the only board test of a fragment-driven leader move in this repo.
- The whole a511 dual-mode sync is worth +0.001 on the board (0.510 → 0.511); this rule is ~8× larger in the sims,
  which is exactly why it deserves one test rather than trust.
- Board noise is ±0.016 per submission; +0.008 cannot be confirmed by one run.

---

## 3. Verdict

**Build it, run it once, and expect it to be indistinguishable from zero unless it repeats the +0.008.**

- The hypothesis in its plain form fails: majority-of-spectra disagreement carries no ranking information.
- The strict form (unanimous + 0.02 explained-intensity gap) is a genuine, out-of-sample-positive signal **and** it
  targets the one place the stack is blind: ranks 1-2 are frozen against every downstream re-ranker, and the fragment
  channel only ever sees ranks 3-25.
- It is cheap (~1 min), fail-closed, and leaves a per-molecule audit, so a bad outcome costs one submission's noise,
  not the pipeline.

**What would make it a real gain rather than a coin flip**: use the neural cosine matrix (already in memory at
`neural_scores.py` line 56-61) instead of the untrained MetFrag-lite. That is the same vote on the scorer the stack
actually trusts, with the same zero extra cost, but it cannot be validated offline (needs the T4 and the checkpoints).

---

## 4. The cell (`kaggle/p500/cespread_cell.py`)

One appended cell, self-contained: it embeds `analysis/formula_eval/frag_rescore.py` verbatim as a string (written to
`ROOT/cespread_frag_rescore.py` and imported, numba if available), reads the molecule's spectra from
`ROOT/effective_query_spectra.parquet` (fallback: `test.parquet` under the competition input), scores **only ranks 1
and 2**, and swaps them when

```
n_usable_spectra >= 3  and  share(rank 2 > rank 1) == 1.0  and  mean(score2 - score1) > 0.02
```

Behaviour, matching the other p500 cells:

- **Rerun**: applies atomically (`os.replace`), backs up `submission_pre_cespread.csv`, asserts the submission did not
  change underneath, asserts row order and every untouched list byte-for-byte.
- **Commit run**: **dry** — computes everything, writes `cespread_dry.csv`, leaves `submission.csv` alone (a fast
  commit has a placeholder; `PIPELINE_DONE` is respected and a missing pipeline keeps the original bytes).
- **Fail-closed**: any exception keeps `submission.csv`, writes `cespread_audit.json` + `cespread_dry.csv`, never
  raises.
- **Audit**: `cespread_audit.json` with `molecules, with_rank2, scored, fires, moved[] (molecule_id, n_spectra,
  win_share, gap, gap_min), skipped{}, timings`; one `[cespread] …` line per run plus the first 12 moves.
- Self-checks at the bottom of the cell (vote arithmetic, the 0.02 boundary, the ≥3-spectra guard, legal lists).

Local test (`work/cespread_local_test.py`, on the visible 400, spectra from `data/test.parquet`):

| case | result |
|---|---|
| real 688-candidate smoke lists (388 molecules have 1 candidate) | 12 with a rank 2, 7 scored, **0 fires** |
| commit run | `submission.csv` byte-identical, `cespread_dry.csv` written |
| planted: rank 1 = C18, rank 2 = the list's own candidate | **6/7 fired**, rank 1 becomes the real candidate, gap 0.35-0.84 |
| malformed list | fail-closed: bytes kept, audit written |

The zero on the smoke lists is expected: those lists were produced by a probe run (388/400 molecules carry one
candidate) and the rule needs three spectra and a clear win.

---

## 5. Files

| file | what it is |
|---|---|
| `work/cespread_measure.py` → `work/cespread_rows_K6.csv`, `cespread_rows_K3.csv` | per-spectrum scores for ranks 1-3 on 1,953 molecule-rows, K=6 and K=3 |
| `work/cespread_final.py` → `cespread_final.txt` | the table in §2b (exact rule definitions, disjoint-shard halves, bootstrap) |
| `work/cespread_decomp.py` → `cespread_decomp.txt` | margin scan, same/diff-formula split, mean-score control, per-run stability |
| `work/cespread_holdout.py` → `cespread_holdout.txt` | held-out halves, mass coverage of the fired set |
| `work/cespread_summary.py` | per-run fire counts, test spectra-per-molecule |
| `work/cespread_build_cell.py` | builds the cell (embeds the scorer verbatim) |
| `work/cespread_local_test.py` | the four local cases above |
| `work/_*.py` | throwaway inspection scripts (notebook dumps, artifact finder) |

Reproduce (Windows, from `C:\Users\adity\Downloads\Enveda`; `py -3.14` has RDKit):

```
py -3.14 -X utf8 analysis\deepseek\work\cespread_measure.py 6
py -3.14 -X utf8 analysis\deepseek\work\cespread_measure.py 3
py -3.14 -X utf8 analysis\deepseek\work\cespread_final.py
py -3.14 -X utf8 analysis\deepseek\work\cespread_build_cell.py
py -3.14 -X utf8 analysis\deepseek\work\cespread_local_test.py
```
