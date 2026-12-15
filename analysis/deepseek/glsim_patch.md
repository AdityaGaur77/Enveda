# glsim patch for `kaggle/p514-kz/casmi26-p514-kz.ipynb` — verdict first

## VERDICT: READY (engineering) — but the offline evidence for the idea was retracted by the leak check; see §A

`analysis/deepseek/patch_glsim.py` verified on the real notebook:
- `P_GLSIM[0]` old-string occurs **exactly once** in the notebook (1 in the whole file, 1 in the VT cell 27).
- After patching, **all 30 cells compile** (patched VT cell included).
- **Local dry run on 3 real molecules works end-to-end**: the reused GLACIER stack (`gl_fuse.run_gl` over
  `gl_runner.py`, site `none`, CPU, `--any-rdkit` for the local 2026.09 RDKit only) scored **30/30 candidates,
  3/3 molecules covered in 24.7 s**, the `0.5·z(cos)` term was added to the top-10 channel scores and the
  top-10 rows were re-sorted (top-5 changed in all 3 molecules; e.g. m_01e922 row 5 `CCOc1ccc…NC1CCCC1` moved
  to rank 1, s 1.596 → 3.609). Fail-closed paths exercised earlier in the same session: a runner error and a
  JSON-serialisation error both left the channel records byte-identical (`out_class3/glsim_dryrun.json`,
  `glsim_patch_verify.json`).

## A. Leak check (asked first — it changes the decision, not the code)

Checked by InChIKey-14 against `ext/massspecgym/MassSpecGym.tsv` (231,104 rows, 28,929 unique InChIKey-14,
fold counts: train 194,119 / val 19,429 / test 17,556):

| subset | n | GLACIER-sim truth top-3 | median cos-rank | note |
|---|---|---|---|---|
| all glsim truths | 44 | 33 (75 %) | 2 | the earlier "GO" |
| **in MSG train fold (GLACIER-trained)** | **39** | 30 (77 %) | 1 | privileged: sim quality memorised |
| MSG val/test fold | 3 | — | — | |
| **LEAK-FREE** | **2** | **1** | **6** | cos 0.007 and 0.061 ≈ 0 |

Rival-side context: pool COCONUT rows (436,515, the source of VT rivals) are **0.0 %** in MassSpecGym — the
truths' simulated spectra were privileged, the rivals' were not. **On the leak-free subset there is no
positive signal**: both truths have near-zero cosine and both are not in the channel top-50 at all
(`channel_rank None`), so the patch's top-10 rows would not even have contained them. The earlier
"74 % top-3, GO" was GLACIER memorising its training structures. The retraction is recorded at the top of
`analysis/deepseek/big_class3.md`.

## B. What the patch does (inside the VT cell, after `vt_lists.json` is read, before the merge loop)

For each positive-mode molecule with channel records:
1. Query spectra = the molecule's real `[M+H]+` spectra; if none, `[M+NH4]+` / `[M-H2O+H]+` spectra relabelled
   as `[M+H]+` proxies (cut at M+H−1.5 / prec+H₂O) — exactly cell 29's frozen H1N1 policy and constants.
2. `gl_fuse.run_gl` (cell 29's runner; pkg found via the same `gl_runner.py` + "glacier" rglob; site =
   the frozen pipeline's pre-built `/kaggle/working/ice_site`; `wheels`/`extra_args` untouched → on Kaggle the
   call is identical to cell 29's GLACIER arm) scores the top-10 VT channel rows: entropy similarity of each
   simulated spectrum vs the query (gl_runner's `score_molecule`, mean over covered spectra).
3. `s_i ← s_i + 0.5 · z(cos)_i` for those rows (z over the ≤10 covered rows, ddof=1, pandas semantics), then
   the top-10 rows are re-sorted by the updated `s` (stable) — the merge's score rule and fill block read the
   new priority; rows 11+ untouched.
4. Fail closed, in layers: no GPU → skip; site marker `.ice_site_ok` missing (fast commit) → skip; package
   not attached → skip; budget `1200 s` minus elapsed, also clipped by the cell's own `NB_T0` session guard
   (never raises the session budget); < 120 s left → skip; any exception → traceback + channel records
   unchanged (merge loop then behaves exactly as the base). The runner itself never raises
   (`run_gl` returns {} on failure) and per-molecule <2 covered rows are skipped.
5. Budget/teardown: workdir `/kaggle/working/glsim_work` removed after the run; one status line
   `[vt] glsim: N/400 molecules re-scored (ok)` is printed into the log for the commit audit.

Cost on Kaggle: 400 molecules × 10 candidates × ≤8 spectra ≈ ≤32 k predictions at the measured ~17/s CPU /
~100+/s GPU ≈ well inside the 1200 s cap on a T4.

## Deploy notes

- The patched VT cell is byte-identical to the base everywhere except the inserted block; a commit run on the
  12 visible molecules will print `simulator site missing` and keep the base behaviour (the site is only
  pre-built in the scoring rerun), i.e. commit-safe by construction.
- The two changes a submitter must accept: (a) the offline evidence is **negative/absent on leak-free
  molecules** (§A) — this is now an unsupported live bet, against the repo's own pattern that offline-unproven
  arms lose on the LB; (b) within the top-10 the neural-rerank ordering is superseded by `fz-s + 0.5·z(cos)`
  (the merge only reads `s`; documented in the code comment).
- If it is nevertheless submitted: keep kmax 1 / fill [3,8] as shipped; the patch cannot insert more than the
  base merge allows, so the downside is bounded to the fill-block reordering of ~10 rows on positive-mode
  molecules.

## Files
- `analysis/deepseek/patch_glsim.py` — P_GLSIM, uniqueness/compile verification, 3-molecule dry run.
- `analysis/deepseek/out_class3/glsim_patch_verify.json`, `glsim_dryrun.json`, `glsim_leakcheck.json` — evidence.
- `analysis/deepseek/p514_cell27_vt.py`, `p514_cell29_glacier.py` — extracted source of the two reused cells.
