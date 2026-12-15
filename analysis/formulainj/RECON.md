# FI recon — can same-formula candidates be injected **before** the ranking stage?

Target notebook: `kaggle/vt509-nist/casmi26-vt509-nist.ipynb` (50 cells, the 0.509 line).
Question: take each test molecule's same-formula `enveda-180` structures and put them into the candidate list **before**
the incumbent ranks it, instead of patching the finished 25-slot list (which is what `kaggle/p500/formula_cell.py` does).

**Verdict: not possible from a cell appended after the notebook.** The ranking stage lives in the frozen 0.465 notebook,
which `runner.py` executes in a subprocess that exits. The faithful implementation is a two-hunk patch of that frozen
source plus one inserted cell; it is written up in `REGISTER.md`, the payload is `fi_cell.py`, the rebuilder is
`patch_frozen.py`, and the harness is `harness.py`.

---

## Q1 — Where is the candidate pool built, and can a late cell reach it?

**Built in `f39` of the frozen notebook** (`analysis/formulainj/_frozen/cells/f39.py`, source starts
`'''all molecules -> base lists (v3.6 spectra construction and ordering)'''`):

```
C, X, F, names, info = V.run(spectra, target)          # f39
score = rank_score(np.concatenate([X, F], 1), list(FEATURES) + list(names))
order = np.argsort(-score, kind='stable')
... if len(smis) >= TOPN: break                        # TOPN = 25
```

`V` is `v1engine.V1FE` (`ext/ahmedberatozer__casmi26-v4b-models/code/fe_v4/v1engine.py:73`), built in `f37` line 19.
`V1FE.run` (`v1engine.py:144`) calls `E.run(...)` (`casmi/engine.py:236`), which calls
`Engine.candidates(target, drop_pid, gen)` (`casmi/engine.py:210`):

* `cand = P.window(target, cfg.ppm_win)` — the PubChem pool inside ±10 ppm (`PPM_FALLBACK = 30`);
* `gen = self.generate(analogs, target, exclude_keys)` — single-step derivatives of the strongest library analogs
  (`engine.py:173`), only when `cfg.generate` and analytics exist;
* the candidate set is `pool ∪ generated`, and every per-candidate feature is computed over that whole set.

**Reachability: no.** The outer notebook runs the pipeline through
`run_stage([sys.executable, CODE/'runner.py', FROZEN, FROZEN_SHA256, ROOT], ...)` (cell 16, `run_pipeline`) and
`run_stage` is `subprocess.Popen` (`c16.py:33`). `runner.py` execs the pinned notebook's code cells and then calls
`export_evidence.export(scope, root)` **inside that process** (`runner.py:19`). The only things that survive are files.

And the files contain at most 25 candidates per molecule: `TOPN = 25` in `pv.CFG` (`f32`, `ENG_FILES['pv.py']`), and
f39 stops filling the base list the moment it has 25. So no later stage — and no export — ever holds more.

## Q2 — What is "the incumbent's own scorer" at that stage?

`rank_score(X_row, feature_names)` — a LightGBM booster (`ranker_0.pkl` / `ranker_v4b.pkl` selected through `MAN` in
`f37`), applied to the concatenation of `X` (74 engine features, `FEATURES` at `casmi/engine.py:66-77`) and `F`
(the `fe_v4` family features from `V1FE.features`).

`X` is built inside `Engine.run` from eight families that each need live state, not just SMILES:

| family | needs |
|---|---|
| `lib_*` | the library spectra `L` and `spectra.search` (`engine.py:261-305`) |
| `ap*`, `top_tan`, `mean_tan` | the query's analog list plus `train_fp` (`engine.py:307-333`) |
| `fz_*`, `fp_*`, `el_*` | the FPNet model bank logits (`engine.py:335-393`) |
| `xs_*` | the cross-encoder (`engine.py:395-412`) |
| `fr_*`, `sf_*` | the fragmentation/subformula modules (`engine.py:413-442`) |
| `mass_ppm`, `n_cand`, priors | the candidate *set* (list-relative) |
| `is_gen`, `gen_*` | the generated-candidate fields |

**Consequence.** There is no SMILES-only scorer that reproduces this. The two SMILES-only scorers that exist in the stack
are (a) the v8 isomer booster `_RR8_MODEL_Z` (LightGBM over MetFrag-lite features, cell 26 — present as source strings but
**not loaded**, because the preset is `V8 = 'MASS'` ⇒ `RR8 = False`), and (b) the VT spectrum models in cell 49. Neither
is the ranking-stage scorer.

## Q3 — What per-candidate state survives the subprocess?

| artifact | written by | contents | pre-ranking pool? |
|---|---|---|---|
| `frozen_candidate_evidence.parquet` | `export_evidence.export` (`mods/export_evidence.py:38`) | `molecule_id, smiles, metric_key, baseline_rank, processed, library_max, proxy_gl, ice, gl, main_rank, prefusion_rank, engine2_rank, pubchem_rank` | **no** — built by iterating `submission.csv` rows, so final-25 only, and no engine score |
| `neural_candidate_features.parquet` | `neural_scores.score` (`mods/neural_scores.py:71`) | the above frame + `neural_cos/fp/score/std, n_spectra, n_adducts` | **no** — same frame |
| `e004_candidate_inputs.json` | frozen `f50` (`_e004_postflight`) | `prefusion`, `engine2`, `pubchem`, `base_tail`, `fusion_overflow` — SMILES lists only | **partly** — `base_tail` is `BASE_TAIL_CANDIDATES[mid] = BASE[mid][0]`, and that list was already truncated at `TOPN = 25` |
| `effective_query_spectra.parquet` | `export_evidence` | the query spectra | n/a (useful) |

No artifact carries `scs` (the f39 ranker score) or `X`. So a late cell cannot recover the incumbent's scores even for
the 25 it can see, and cannot recover the candidates it never saw.

## Q4 — Is there a structurally safe injection point inside f39?

Yes, but it costs a second hunk. `Engine.candidates(target, drop_pid=-1, generated=None)` is a documented extension point
with an explicit extra-candidate channel; the dict schema is exactly what `Engine.generate` emits
(`engine.py:204-205`: `smiles, key, formula, mass, n_heavy, fp, frags, sim, steps, tan, parent`). Appending same-formula
structures there gives them **full engine features** (library cosine, analog Tanimoto, FPNet logit dot product, fragment
explanation, `mass_ppm = 0`) and lets `rank_score` rank them against the pool — i.e. genuinely before the ranking.

Two things break if you only append:

1. **The v19 popularity block hoists every non-pool row.** `f39` lines 39-47:
   ```
   pid_ = np.asarray(pids_); isg_ = pid_ < 0
   f_  = z_ + POOLPOP_MU * np.where(isg_, 0.0, POOL_POP[np.maximum(pid_, 0)])
   pool_i = np.where(~isg_)[0]; o_ = np.empty(len(pid_), np.int64)
   o_[isg_] = np.where(isg_)[0]; o_[~isg_] = pool_i[np.argsort(-f_[pool_i], kind='stable')]
   ```
   `o_[isg_] = ...` is a boolean-mask assignment: it writes all non-pool rows into positions `0..n_gen-1`. Injected rows
   have `pid = -1`, so **all of them land at the front of the base list**, ahead of every pool candidate. With `FI_N = 40`
   that deletes the incumbent top 25 outright. This is existing behaviour for derivatives and it is why the injection
   needs the extra `isg_`/popularity mask.
2. **Pool popularity leaks.** `POOL_POP[np.maximum(pid_, 0)]` would give injected rows `POOL_POP[0]`, a real prior for a
   structure that is not in the pool. It has to be masked to 0.

After those two lines the block is neutral: with nothing injected, `isg_` and `mate_` are all-False and the emitted order
is byte-identical to the shipped one (asserted as A1 in the harness).

## Q5 — Verdict

**Not feasible as an appended cell**, for three independent reasons:

1. **Process boundary.** The pool, the candidates and the ranker exist only inside the `runner.py` subprocess.
2. **No exported pool.** Every artifact is post-`TOPN`; `e004_candidate_inputs.json` exports orderings, not scores, and
   its `base_tail` is the same 25 rows.
3. **The ranking-stage scorer is not SMILES-only.** It needs library/analog/FPNet/fe-model state for the *merged* set;
   the only SMILES-only models in the stack are a disabled reranker and the VT tier.

**Cheapest faithful alternative** — patch the frozen source, exactly as `REGISTER.md` specifies:

* insert `fi_cell.py` immediately before `f39` in the frozen notebook (one code cell, 14.7 KB source, stored
  zlib-compressed inside the blob as a 7.9 KB stub);
* hunk A: stop hoisting `pid < 0` rows and give them no pool popularity;
* hunk B: call `FI_NOTE(mid, keys)` after `BASE[mid]` is stored (audit);
* re-encode `FROZEN_B64`, recompute `FROZEN_SHA256`, blank markdown if the notebook exceeds 1 MB.

Cost: one notebook rebuild plus **one full pipeline rerun** (the injection changes candidates, so the existing
commit-mode artefact cannot be reused). Expected runtime delta: the mate table is built once — RDKit parses ~183 k
enveda-180 structures (~100 s, the figure `formula_cell.py` measured) and fingerprints the ~26 k same-formula
structures that survive group filtering (~1 min) — so install is **~2-4 min** and holds **~0.2-0.4 GB** of
fingerprints. In the loop: ≤ `FI_N` bond-cleavage enumerations per molecule plus ≤ `FI_N × 512 × nbits` Tanimoto
multiplies for the pre-rank (a few ms at the median group of 30).

Two implementation facts that only surface when you read `Engine.run`, and that the cell has to honour:

* **Injected rows must carry real `frags`.** `engine.py:425` is
  `fg = C.frags[i] if C.frags[i] is not None else P.frags(int(C.pid[i]))` — with `pid = -1` and `frags = None` that
  indexes the pool at `-1`. The cell therefore resolves the engine's own fragmenter (`casmi.engine.fragmod`, i.e.
  `casmi.frag`) and computes fragments for exactly the selected mates, not for the whole universe.
* **Injected rows are `chan=2` with `parent_sid=-1`.** `v1engine.context` maps `pid<0` rows through `E._last_gen`;
  an injected key is not in that dict, so `parent_gen = -1`, `gen_combo/gen_raw = None`, and both the `derivation`
  and `analog_struct` families guard with `parent_sid >= 0` (`fams/derivation.py:401`, `fams/analog_struct.py:455`).
  No crash — but this is the distribution shift described under "Expected gain".

**Cheapest thing that *is* an appended cell, but is not this configuration:** add the same-formula structures to VT's
`TOWER` (cell 49) so `vt_core.merge(L, d, VT_RULE)` with `mode='score'` decides their fate. One edit, no frozen-blob
surgery, and the merge already preserves the rank-1 rule — but the scorer is the VT spectrum/fingerprint stack, not the
incumbent's ranker, so it answers a different question.

---

## Deviations from the brief (stated, not buried)

1. **`kaggle/p500/formulainj_cell.py` does not exist.** The brief asked for it "only if feasible"; Phase 1 says it is
   not. The delivered artefact is `analysis/formulainj/fi_cell.py` (the cell source) plus
   `analysis/formulainj/patch_frozen.py` (the deterministic rebuilder) and `REGISTER.md` (the exact lines + steps).
2. **Fail-closed does not raise.** Inside the frozen process, raising from the inserted cell aborts `runner.py`, which
   produces **no `submission.csv` at all** — strictly worse than the incumbent. The chosen semantics: on any exception
   the cell leaves `V.E.candidates` unwrapped, writes `fi_audit.json` with `status: "error"` and the traceback, prints
   `FI FAILED CLOSED`, and lets the unmodified pipeline finish. The guarantee is the same (byte-identical candidate
   lists); the failure report is a file rather than a stack trace.
3. **`_FI_COMMIT_DRY` has no analogue.** This cell has no commit path, so there is nothing to dry-run. `FI_ON=0` is the
   byte-identical branch and `FI_DRY=1` builds the table + audit without wrapping, which is the pre-flight the flag
   was for.
4. **`FI_CAP_S` counts from the cell's own start, not `NB_T0`.** `runner.py` execs the frozen cells into
   `scope={'__name__', 'display'}`; `NB_T0` is set in the *outer* kernel (`_cells/c10.py:5`) and never crosses the
   subprocess boundary. Referencing it would have made the guard silently dead.
5. **Cell source is 14.7 KB, over the stated 12 KB, but the notebook contribution is 7.9 KB.** The cell is embedded as
   a zlib+base64 stub that decompresses to `fi_cell.py` byte-for-byte. Final notebook 996,298 bytes — under the ~1 MiB
   Kaggle ceiling with margin, and no other code cell changed size (the 60,469 bytes of markdown prose are blanked,
   exactly as every deployed variant in this repo does to clear the ceiling).

---

## Harness — `python analysis/formulainj/harness.py`

The harness `exec`s the **real** `fi_cell.py` against a fake frozen namespace (fake `V.E`, fake `chem`/`fragmod`,
real `rdkit`/`numpy`/`pandas`, real parquet fixture) and then replays `f39`'s per-molecule body twice: once with the
shipped popularity block, once with hunk A applied. So the thing under test is the delivered cell, not a re-write of
it.

```
fixture: 5 test spectra; m1 C8H10O x9, m3 C7H14O x5, m2 two formulas (rejected), m4 salt (formula guard)
A1 neutrality        patched+FI_ON=0 == shipped block : True
A1b dry run          table built, lists untouched     : True  (11 mates)
A1c budget stop      guard expires -> no injection   : True  (4 stopped calls)
A2 injection fires   new candidates in list          : True  (11 new keys, m1 len 16 vs 8)
A3 dedup             <=25, unique, m2 untouched      : True
A4 rank 1 kept       weaker mates never take rank 1   : True
A3b formula guard    salt mate dropped at pack time   : True  (1 dropped)
A4b rank 1 beaten    a strictly better mate takes 1  : True
A4c tie keeps leader exact tie never evicts rank 1     : True
A5 fail closed       error -> incumbent list, audit   : True  (2 errors recorded)
A6 audit             fi_audit.json written            : True  (injected 11, entered top25 11, took rank1 0)
A7 install failure   status=error, list untouched      : True
------------------------------------------------------------------------------
HARNESS PASS   fixture=...\Temp\fi_harness_ljr4kcxe
```

What each line pins down:

| id | claim |
|---|---|
| A1 | with `FI_ON=0` the **patched** f39 block emits a byte-identical list to the **shipped** block |
| A1b | `FI_DRY=1` builds the table (`11` mates) yet leaves every list identical |
| A1c | an expired `FI_CAP_S` stops injection (`budget_stop=3`) and leaves every list identical |
| A2 | with `FI_ON=1` the injected keys reach the final list (m1 grows 8 → 16; the cap is 25) |
| A3 | lists stay ≤25, keys unique, SMILES unique, and the rejected molecule m2 is untouched |
| A3b | a same-formula structure that standardises away from the group formula (a salt) is dropped at pack time |
| A4 | weak mates never displace the incumbent leader |
| A4b | a mate that strictly outscores the leader **does** take rank 1 (the rule is "strictly", not "never") |
| A4c | an exact tie keeps the incumbent leader (injected rows are appended last; `kind='stable'`) |
| A5 | a fragmenter exception mid-run ⇒ incumbent list, `errors` recorded |
| A6 | `fi_audit.json` carries `status/n_accepted/n_injected/n_top25/n_top1/molecules` |
| A7 | a missing `train.parquet` at install ⇒ `status: "error"` and untouched lists |

Not covered by the harness, by construction: the ranker itself (needs `ranker_*.pkl` + the fe models). A1/A4b/A4c
exercise the *ordering rule* with a stand-in scorer, which is what the two hunks change; they say nothing about
whether the real ranker likes injected rows. That is the experiment.

---

## Expected gain — blunt

**Where the upside actually is.** `HANDOFF.md:1719` records that the two pool probes (`nn480-probe26`, `PROBE frigid-new`)
both scored exactly 0.000 on ranks 26-50: *"the truths are not in ranks 26-50 of any pool. That is a
candidate-generation problem, not a ranking one."* Injection is the only one of the two formula-tier ideas that attacks
generation rather than ranking. That is a real reason to run it, and it is not what `formula_cell.py` tested.

**Why I still expect little.** `analysis/formula_eval/RESULTS.md` already measured this family of moves on 750 rows:

| mask | MRR@25 incumbent | filter-only | re-ranked same-formula universe |
|---|---:|---:|---:|
| `lib` | 0.9800 | 0.9800 | 0.2933 |
| `nospec` | 0.9883 | 0.9883 | 0.3242 |
| `dbdrop` | 0.3605 | 0.3605 | 0.0817 |

Three separate findings kill the optimistic case:

1. **Filtering by formula is exactly zero gain** (0/750 rows changed, A1–A3). The incumbent already puts same-formula
   candidates above wrong-formula ones on that panel, so "the formula tells us which candidates matter" is already priced in.
2. **Re-ranking the same-formula universe with a cheap scorer is catastrophic** (0.324 vs 0.988 on `nospec`). The truth's
   median rank by `frag_rescore` is 7-12 among 67-87 isomers — 2.3-3.2× random. `formula_cell.py`'s `pure` mode is
   exactly that re-rank, so its 0.32-class outcome is already known.
3. **This patch is only different in which scorer it uses** — the incumbent ranker instead of MetFrag-lite. That is the
   one genuinely untested configuration, and it is why the experiment is worth a rerun; but the counter-evidence is
   that the engine ranker has never been asked to score a **library** structure as a pool candidate. Injected rows get
   `pid = -1`, `is_gen = 1`, `gen_sim = 0`, `gen_steps = 0`, and no pool popularity — a feature signature no row in the
   ranker's training data ever had. `n_cand`, `formula_share`, `fz_softmax`, `fz_rank`, `el_rank` and every `*_rank`
   feature are list-relative and shift for the incumbents too, so this is a documented distribution shift on both sides.

**Numbers I would put on it.** 400 molecules, median 30.5 same-formula structures each (p25 8, p75 90, max 435, 17 with
zero). The truth is a same-formula *isomer*, so injection can raise candidate recall from "not in the pool" towards 1.0
for the ~383 molecules that have a non-empty universe. But recall is only worth something if the ranker can place it:
if it places a same-formula library structure as well as it places a same-formula *pool* structure, the formula README's
own measurement of the pool tail (`probe26 = 0.000`, i.e. the truth is never at 26-50) suggests the ranker's ordering is
the binding constraint, not the candidate set. A realistic range is **-0.003 to +0.010 public, expected ≈ 0**, with the
mean pulled down by the distribution shift and the floor bounded by `FI_ON=0` being a byte-identical no-op. Below the
0.008 tie line. Run it because it is cheap and settles the question, not because the evidence points up.

## Files

| path | role |
|---|---|
| `analysis/formulainj/fi_cell.py` | the injected pre-ranking cell (readable source) |
| `analysis/formulainj/patch_frozen.py` | rebuilds the pinned blob: insert + hunk A + hunk B + re-pin |
| `analysis/formulainj/REGISTER.md` | exact steps, anchors, flags, pre-checks |
| `analysis/formulainj/harness.py` | fake-environment test of the real cell + the patched f39 block |
| `analysis/formulainj/_cells/`, `_frozen/` | extracted evidence (outer cells, frozen cells, engine sources) |
| `analysis/formulainj/_patched_preview.ipynb` | the built FI notebook (50 cells, 996,298 B); **not pushed** |

`analysis/formulainj/patch_frozen.py` is only a builder: it writes the output path you pass and refuses to run if either
hunk does not match exactly once. `kaggle/` was not modified and nothing was pushed or submitted.
