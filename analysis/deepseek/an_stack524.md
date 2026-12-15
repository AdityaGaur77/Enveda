# AN-STACK-524 — the five 1205 public notebooks vs our `kaggle/p521`

Scope: `ref_notebooks/1205/*` (5 notebooks, identical dataset list: 18 datasets + 1 kernel source), diffed
cell-by-cell against `kaggle/p521` (LB 0.521). Raw evidence: `analysis/deepseek/_an524_cells.json`
(normalized code cells + hashes), `_an524_detail.txt` (full diffs and full new-cell source), `_an524_md.txt`
(all markdown). Nothing here is a Kaggle push or a submit, and no score printed by these notebooks is treated
as a measurement.

## Defaults rejected

**D1 — Re-run the notebooks and check that 0.524 reproduces.** The batch has **zero output cells** (5/5
notebooks), there is no saved 0.524 run under `kaggle/` (`kaggle/p524*` hold only the notebooks), and the one
number that is stated (0.524) is stated by two notebooks whose code and markdown cells are cell-for-cell
identical (`omer` and `xuch`). Re-running would cost one 6.5–8 h GPU run to re-measure a number that is
already the stated premise, and it would still not say what is new. Replaced by exact cell hashing and
read/write-path tracing.

**D2 — Add the per-notebook deltas (0.524 + share knob + parallax).** Three of the five notebooks claim no score
at all, one is a code-identical clone, and the fifth's only score is the 0.524 we already have, so there are no
deltas to add. `an_stackaudit.md` measured the same reflex on a common bench and got a "stack" **0.0003 below
its best single arm** — the arms were not additive. Replaced by row-partition plus break-even arithmetic on the
board's own rank values.

**D3 — Trust the prose ("code is identical", "only text changed") and copy the biggest cells.** The prose is
right for `mize` and `xuch` (0 unique code cells each), which is exactly why they add nothing; and `kozy`'s
"everything else unchanged" hides the interaction that decides whether its one-line change is observable at
all: `STRAT` deletes the analog insert on every weak row. Also, the same code is described with two different
commit row counts ("12 visible molecules" in the config comment vs "400 molecules" in `omer`'s prose), and
neither can be checked. Replaced by a hash map plus tracing every cell's writes.

---

## Verdict

- **The batch is one notebook in five copies plus two independent deltas.** 34 code cells are byte-identical
  (after CRLF/trailing-whitespace normalization) across all six notebooks including `p521` (`p521` has 36
  cells total; the five public ones have 40 or 41); `omer`/`xuch`/`mize` share all 40 of `omer`'s cells,
  `kozy` 39, `roma` 40. `xuch` also has identical markdown.
  Everything reduces to:
  1. `AN2_TOP_SHARE 0.5 → 1.0` in the analog rank-2 insert (`kozy`),
  2. one new 286-line "Spectral Parallax" cell appended last (`roma`).
- **Those two deltas write disjoint rows, so they stack.** `STRAT` (`STRAT_GROUP='weak'`) replaces every weak
  row's list with a snapshot taken *before* the overlay and before AN2, so the share knob is unobservable on
  the 270/400 weak rows; `roma` only ever plans and applies to weak rows. The intersection is empty — see
  "Why G and H can stack".
  This is the **only** stack in the batch.
- **No delta in the batch can touch rank 1.** AN2 asserts `out[0] == lst[0]`; `roma` asserts
  `new[0] == old[0]` and excludes the leader's identity. The only rank-1-capable cell is the overlay `p521`
  already has. The batch is a ranks-2–5 bet, i.e. a bet on the analog/VT hit rate, not on a reranker.
- **No component carries a score claim.** `kozy` and `roma` state none; `mize` states none and is code-identical
  to `omer`. The only measured number in the batch is the 0.524 that `omer` attributes to its own v1, restated
  by a clone. S1/S2 below are therefore an option, not a forecast.

## What the comparison shows

- **One program, five publications.** After normalization the only code differences in the whole batch are two:
  the `kozy` knob and the `roma` cell. Titles ("Beyond 0.524", "Group-Aware Late Reranking", "Spectral
  Parallax") do not correspond to code differences.
- **The 0.524 arm itself is a small delta on `p521`.** It is two edited cells (+18 lines: runtime caps and a
  `smiles` field in the analog dump; an overlay session guard) and four new cells (snapshot 9, AN2 87, weak
  helper 22, STRAT 55) — 191 added lines, no model, no data. (The author's "three small cells, about 90 lines"
  counts the 9 + 22 + 55 late cells and omits the 87-line analog insert; that insert is new relative to `p521`,
  which has no `_an2` at all.) It is the only arm here with a stated board result.
- **The population is partitioned by library status, not by model.** Weak = `library_max < 0.825` and the
  external library left rank 1 alone and positive-mode only. On the visible file that is 270 of 400 molecules
  (author). The mode condition alone caps weak at the **276** molecules whose spectra are all positive (I
  counted `data/test.parquet`: 400 molecules, 1213 spectra, 987 positive / 226 negative); the other 124 can
  never be weak. So the split is 270 weak / 130 nonweak, and AN2's post-STRAT domain is at most those 130.
- **The tails are almost empty where the stack writes.** The author's board probes: outside the weak group
  rank 2 carries about a tenth of the score; inside the weak group ranks 2–25 carry about 0.001 in total. The
  weak group itself holds 0.127 of the 0.500 lineage's score (`analysis/formulainj/_cells/c00.md`), i.e. ~25 %
  of MRR. This is why both deltas are low-downside and why their upside is entirely the hit rate of the
  candidate proposers.

## Notebooks compared

| notebook | score it claims | evidence for the claim | code cells | unique code cells vs `omer` | what it actually adds |
|---|---|---|---|---|---|
| `omerfarukmerey_...rerank-only-where-it-helps` | **0.524 public** | md: "Public score 0.524. Version 1 of this notebook made that submission." No output cell. | 40 | — (reference) | the 0.524 arm: 2 edited + 4 new cells on `p521` |
| `xuchentao_casmi26-0524-strat` | **0.524** (inherited) | md cells are **identical** to `omer`'s; code cells identical too. Not an independent run. | 40 | **0** | nothing |
| `mizeroluckygall_...group-aware-late-reranking-on-v66ag` | none | md rewritten, no numeric result; cites V66AG "at 0.517 MRR@25" | 40 | **0** | nothing in code; prose only |
| `kozykappa_...beyond-0-524-late-stage-rerank-tuning` | none | md: "Variant C: analog insert for all eligible molecules (share 1.0) … everything else unchanged" | 40 | **1** (`5941be0e8032`) | `AN2_TOP_SHARE 0.5 → 1.0` |
| `romantamrazov_casmi-2026-spectral-parallax` | none | md is an acknowledgements paragraph; no score statement | 41 | **1** (`64caad4f860c`) | the 286-line parallax cell, appended last |

The listing order that put `roma` first is not a score. File hashes differ (metadata), but `xuch`'s code and
markdown cell hashes are identical to `omer`'s; `mize`'s code cell hashes are identical, markdown differs.

## The cell map

Hashes are `sha1` of the cell source after CRLF→LF and trailing-whitespace stripping. Indices are 0-based in
the notebook's full `cells` array (the same index `_an524_cells.json` stores).

| hash | lines | where | role | writes `submission.csv` | can move rank 1 |
|---|---:|---|---|---|---|
| `4893a5a402b2` | 263 | `p521[32]` | analog channel (p521 version) | no (dump) | no |
| `ed46014f3029` | 271 | `omer[33]` `kozy[32]` `roma[32]` | analog channel + caps + `smiles` dump | no (dump) | no |
| `555c58ba8647` | 144 | `p521[35]` | formula-consensus overlay (p521) | yes (all rows) | yes |
| `4a46ed9a3512` | 154 | `omer[38]` `kozy[36]` `roma[36]` | overlay + 8.6 h guard + fail-closed | yes (all rows) | yes |
| `01529a776b24` | 9 | `omer[37]` `kozy[35]` `roma[35]` | snapshot → `submission_pre_overlay.csv` | no | no |
| `f15f87b3a0aa` | 87 | `omer[39]` `roma[37]` | AN2, `AN2_TOP_SHARE=0.5` | yes (eligible rows) | **no** (assert) |
| `5941be0e8032` | 87 | `kozy[37]` | AN2, `AN2_TOP_SHARE=1.0` | yes (eligible rows) | **no** (assert) |
| `1fdd11d04580` | 238 | `omer[40]` `kozy[38]` `roma[38]` | ICEBERG+GLACIER fusion (AS355) | yes | yes (fusion can reorder) |
| `f0d72dbb7cb7` | 22 | `omer[42]` `kozy[39]` `roma[39]` | weak-group helper (function only) | no | n/a |
| `62826e24007a` | 55 | `omer[44]` `kozy[40]` `roma[40]` | STRAT whole-list swap | yes (weak rows) | yes, indirectly |
| `64caad4f860c` | 286 | `roma[41]` | spectral parallax | yes (weak rows) | **no** (assert) |

## Every change

`p521` → `omer` (the 0.524 arm) plus the two later deltas. "Write set" means rows of `submission.csv` whose
list can change after the cell has run.

| id | cells | what it does | write set | rank 1? |
|---|---|---|---|---|
| **A** | `4893a5a402b2`→`ed46014f3029` (`p521[32]`→`omer[33]`, 263→271) | hard caps `ANALOG_LOOP_CAP_S=2700`, `ANALOG_END_HOURS=7.25`; subprocess timeout 3600→900 s; `dumped[mid]` now also stores `smiles` for the top-5 ik14; audit printed. In dump mode the new lists are **not written** — only `analog_cands.json` / `analog_audit.csv`. | none directly; **enables** AN2 and `roma` (both read `smiles` from `analog_cands.json`) | no |
| **B** | `555c58ba8647`→`4a46ed9a3512` (`p521[35]`→`omer[38]`, 144→154) | wraps `apply_overlay(...)`: skip after 8.6 h, on exception keep the file and re-raise only in the commit run. The overlay itself is unchanged. | any of the 400 rows the overlay reorders | yes — a clear same-formula challenger at rank 2/3 can take rank 1 |
| **C** | new `01529a776b24` (`omer[37]`, 9) | copies `submission.csv` → `submission_pre_overlay.csv` (pre-overlay, pre-AN2, pre-ICE/GL). | none | no |
| **D** | new `f15f87b3a0aa` (`omer[39]`, 87) | analog rank-2 insert. Eligible = `direct < 0.80` ∧ top analog `pred ≥ −0.5` ∧ the key has a `smiles`. Chosen = top `round(0.5·n)` of eligible by ranker score. Inserts/reorders **one** structure to slot 2; `assert out[0] == lst[0]`. | eligible rows (subset of all 400) | **no** |
| **E** | new `f0d72dbb7cb7` (`omer[42]`, 22) | defines weak = `library_max < 0.825` ∧ `rank1(pre_apex_extlib) == rank1(pre_uniq)` ∧ every spectrum positive. Pure function. | none | n/a |
| **F** | new `62826e24007a` (`omer[44]`, 55) | `STRAT_GROUP='weak'`: replace each weak row's list with its `submission_pre_overlay.csv` row; nonweak rows untouched. Last cell in the base/`kozy` order, fail-closed. | 270/400 weak rows (author); 130 nonweak untouched | yes, indirectly (restores the pre-overlay rank 1) |
| **G** | `f15f87b3a0aa`→`5941be0e8032` (`kozy[37]`, 87) | one line: `AN2_TOP_SHARE 0.5 → 1.0`. Chosen grows from the top half to all eligible by ranker score. Verified: this is the **only** differing line between the two 87-line cells (`an524_s1check.py`). | eligible rows; after F only eligible ∩ nonweak | **no** |
| **H** | new `64caad4f860c` (`roma[41]`, 286) | spectral parallax. Plans only weak rows with an 18 ppm neutral mass; challengers from analog top-5 (`direct<0.80`, `pred≥−0.5`), VT top-5 (`z≥−0.30` vs an anchor), or ids already in the list; requires ≥2 same-formula refs among the top 8, the leader or runner-up of the same formula, `abs(ppm+1.5) ≤ 8`, ICE and GL both ≥0.25 and margins ≥0.045 (both engines) / 0.085 (one), rank 2 only when both engines agree, same formula as the leader and margins ≥0.10; insert at 2–5, cap 240 queries / 1050 s. | weak ∩ mass-filtered ∩ ≤240 rows | **no** |

Two rows in the table are easy to get wrong:

- **D/G are not observable on weak rows.** F runs after them and rewrites those rows from a snapshot that
  predates D, B and `1fdd11d04580`. So the net write set of D and G is *eligible ∩ nonweak*, not "eligible".
- **H is not a reranker.** It inserts identities that the list did not contain (or moves an existing one up),
  but it never moves rank 1 and it only drops duplicate identities while re-inserting. Its candidate
  source is the analog/VT channel, so its value is that channel's hit rate.

## Why G and H can stack (disjointness)

1. **F partitions the rows.** `STRAT_GROUP='weak'` → `pick = {m : m in weak}`. For every `m in pick` the list
   is replaced by `snapshot[m]`; the snapshot was written before the overlay and before AN2/ICE+GL. Therefore
   after F, a weak row's list is a function of the snapshot only. G's inserts on weak rows are erased; G's
   observable writes are `eligible ∩ nonweak`.
2. **H partitions the rows the same way.** Both the planning loop and the application loop skip `m not in
   weak`; `weak` is computed by the same `_weak_group(work, lib_tau=0.825)` from the same three static files
   (`frozen_candidate_evidence.parquet`, `submission_pre_apex_extlib.csv`, `submission_pre_uniq.csv`) plus
   `test.parquet`. H's writes are `weak ∩ mass ∩ ≤240`.
3. **The two write sets are therefore disjoint by construction**, and both are whole-row list replacements —
   neither cell touches any other row. No shared mutable state either: H reads `submission.csv` after F
   (hence the snapshot lists), `analog_cands.json`, `vt_lists.json`; G reads only `analog_cands.json`.
   The set `weak` is invariant to both: it is computed from files written long before either cell runs.
4. **Ordering is forced, not incidental.** H must run after F (it consumes the post-STRAT lists and the
   `_ice_fuse`/`_gl_fuse`/`_fw_left` globals from `1fdd11d04580`). The `roma` notebook already does exactly
   that. Swapping them would make H read AN2-edited weak lists, i.e. overlap — do not reorder.
5. **One failure mode weakens the proof, and both cells fail closed on it.** If any of the three static files
   is missing, `_weak_group` raises: F catches and keeps `submission.csv`; H catches, restores
   `submission_0524_control.csv` and records `status`. So the partition cannot silently degrade into overlap.

`an_stackaudit.md`'s warning still applies at the *effect* level: disjoint rows do not make two effects
additive in MRR. Here additivity can only fail if the arms compete for the same rows or the same rank slots;
they write different rows, and the only shared input is the frozen `analog_cands.json`, which neither writes.

## The two stacks

Both start from `ref_notebooks/1205/romantamrazov_casmi-2026-spectral-parallax/casmi-2026-spectral-parallax.ipynb`
(41 code cells = the 0.524 base + `64caad4f860c`). They differ by **one line**.

### S1 — share 1.0 + parallax (the disjoint stack)

Exact build: in the `roma` notebook, full-cell index **37**, source hash `f15f87b3a0aa`, replace

```
AN2_TOP_SHARE = 0.5       # at most this share of the eligible molecules, highest ranker score first
```

with

```
AN2_TOP_SHARE = 1.0       # at most this share of the eligible molecules, highest ranker score first
```

Nothing else. `an524_s1check.py` confirms that this single line turns `roma`'s AN2 cell into `kozy`'s
`5941be0e8032` and that the two cells are otherwise identical, so the resulting notebook is exactly
"`kozy` + `roma`'s cell" with the same cell indices. (Equivalent construction: take `kozy`'s notebook and
append code cell `64caad4f860c` after `62826e24007a`.)

- **Rows:** G writes `eligible ∩ nonweak` (≤130 rows; 124 of them have at least one negative spectrum); H
  writes `weak ∩ mass` (≤270, cap 240). Empty intersection.
- **Rank 1:** untouched by both. Roughly 0.44 of the score sits at rank 1 and cannot move.
- **Cost:** identical to S2 plus a string comparison; no extra model, no extra runtime.
- **Why it is the primary:** it is the only combination in the batch that exercises both independent deltas
  without either one being able to overwrite the other.

### S2 — parallax alone (the attribution arm)

Exact build: the `roma` notebook **verbatim**, no edits (share stays 0.5). Equivalently: `omer`'s notebook
plus code cell `64caad4f860c` appended after `62826e24007a`; the two constructions are the same 41-cell
program.

- This is the public notebook. Running it is the only way to measure the parallax cell on the measured 0.524
  base, because `roma` states no score and no one else has run it.
- S2 is not a second gain idea; it is the control that makes S1 interpretable. It costs the same GPU run
  minus one line.

### What each outcome means

| S1 | S2 | reading |
|---|---|---|
| > 0.524 | > 0.524 | both deltas live; ship S1 |
| S1 = S2 | > 0.524 | parallax carries it; the share knob is unobservable (expected — F erases it on 270/400 rows) |
| S1 > S2 | ~0.524 | the share knob carries the stack; parallax is a no-op |
| ≤ 0.524 | ≤ 0.524 | neither; keep the 0.524 arm and stop |

Read `[an2] applied: {...}` (`eligible`, `chosen`, `changed`) and `parallax_0524_report.json`
(`status`, `counts`, `changed`) before interpreting the LB. A `status` of `session guard`, `rdkit version
mismatch` or `no qualified challengers` means the arm did not run; an `eligible` of 0 means S1 was S2 by
construction.

### Expected size (arithmetic, not a forecast)

Using the author's board scale (~125 scored molecules public), a truth at rank 2 is worth 0.004, rank 3
0.00267, rank 4 0.002, rank 5 0.0016; pushing a rank-2 truth to rank 3 costs 0.00133, and rank 1 never moves.

- **G (AN2 at rank 2, nonweak):** the author measures rank 2 holding about a tenth of the score outside weak.
  If a tenth of the inserted rows already had their truth at rank 2, the expected loss per insert is
  `0.1 × 0.00133 = 0.00013`. The insert breaks even at a **3.3 % hit rate** (absent truth → rank 2). The
  same channel's deployed five-slot insert was priced at +0.046 board MRR [0.035, 0.058] on its own bench
  (`an_mix.md`), which is evidence about the channel's hit rate, not about these particular rows; if that
  rate survives the cold-library discount above, G is positive-EV whenever the eligible set is non-empty.
- **H (ranks 2–5, weak):** the author measures ranks 2–25 inside weak at ~0.001 of the score in total, so the
  expected displacement loss is ~1e-5 per insert. The downside ceiling is instead the author's own two
  *ungated* fill arms on weak ranks 2–9, which lost 0.003–0.004 (0.517/0.518 vs 0.521). `roma` is far more
  gated (two simulated spectra, formula, ≥2 refs, margins), so its arm-level range is about −0.004 (if it
  displaces as many rank-2 truths as the ungated fills did) to +0.004 × (converted rows).
- Neither arm can reach the rank-1 mass, so the stack cannot produce a large swing in either direction.

### Runtime and failure modes

- Base run 6.5–8 h. H has a 1050 s budget and refuses to start with <300 s left
  (`deadline = min(t0+1050, t0+_fw_left()-60)`), so on a slow T4 **S1 degrades to `kozy`** — the share knob
  still ships. This is fail-closed: `submission_0524_control.csv` is restored.
- H also refuses unless RDKit is exactly `2026.03.3`, and it needs the ICE+GL globals (`_ice_fuse`, `_gl_fuse`,
  `_ice_pkg`, `_gl_pkg`, `_FW_SITE`, `_fw_left`) from the fusion cell. With the base notebook's
  `ICEGL_GL_POLICY == 'AS355'` it reuses the AS355 lists; any other policy makes it build an extra GLACIER
  input set (`_fw_gl_items`) instead.
- The stack adds no new input, no model and no network call. All 18 datasets + the one kernel source are
  already attached.

## The library-match gate (the `an_mix` lesson)

Rule used to accept or reject: the hidden molecules have no close library relatives, so reject anything that
only wins via a library match. Applied to each component:

- **STRAT is the one mechanism that reads library status, and it uses it to *stop* reranking**, not to match.
  The arm that contains it is the only one in the batch with a stated board result (0.524), and it is exactly
  the `an_mix` lesson turned into an arm: where there is no library relative, the late rerankers have nothing
  to gain. (STRAT itself was not isolated; it reverts three stages at once.)
- **G is gated to `direct < 0.80`** — it fires only where there is *no* library match, so it cannot be a
  library-match win. It still needs a library *neighbour* one biotransformation away. `an_mix.md` prices that
  dependence: the analog insert is worth +0.0745 on the warm library and +0.0178 on the cold one (no
  `enveda-180`). Use the cold number as the prior for its size on hidden molecules, not the warm one.
- **H requires no library match either.** It proposes same-formula structures and accepts only after both
  simulators clear a margin, so its acceptance test is spectral, not a library lookup. Its *proposer* is the
  same analog channel, so the same cold-library discount applies.
- **What the rule does reject:** the two arms the 0.524 author already measured and dropped — filling weak
  ranks 2–9 with documented natural products of the measured mass (0.517) or with documented NPs plus
  generated analogs (0.518). Those are library-match fills and they lost to the 0.521 base. `roma` sits next
  to that idea (it fills ranks 2–5) but differs in the two ways that matter: it never touches rank 1, and it
  requires two independent simulated spectra to agree. If a later variant of `roma` drops the margin gate, it
  becomes the 0.517/0.518 arm and should be rejected.

## What I could not measure

- **No outputs anywhere.** All five notebooks have 0 output cells, so no printed audit (`[an2] applied`,
  `[strat] applied`, `[spectral-parallax]`) can be checked. The `"weak":270,"changed":0` line quoted in
  `omer`'s prose has no artifact behind it, and the same code's config comment says the smoke commit ranks
  12 molecules, not 400.
- **Only one score exists.** `omer`'s 0.524 is restated by a code-and-markdown-identical clone. `mize`,
  `kozy` and `roma` state no score. No delta can be priced from the batch itself.
- **No 0.524 intermediate files locally.** `frozen_candidate_evidence.parquet`, `analog_cands.json` and
  `vt_lists.json` are not in the repo, so I could not recompute the weak set or AN2 eligibility. The
  independent check I could do is the mode cap: 276/400 molecules are all-positive, so 270 weak is consistent
  and leaves at most 6 positive nonweak molecules; 124 molecules can never be weak.
- **The clean-sim gate numbers are not board counts.** `an_gate_main.json` says the public gate
  (`lib<0.825 & positive`) selects 83/234 on the leak-free judge and that undoing the rerank there loses
  0.0715 — directionally supportive, different population. Do not quote it as an LB delta.
- **`kozy`'s share knob has never been scored**, in public or here. Its value is an arithmetic break-even
  (§ above), not a measurement.

## Reproduce

```
py -3 analysis\deepseek\an524_align.py      # cell alignment + hashes -> _an524_cells.json
py -3 analysis\deepseek\an524_detail.py     # diffs + full new cells -> _an524_detail.txt
py -3 analysis\deepseek\an524_md.py         # all markdown -> _an524_md.txt
py -3 analysis\deepseek\an524_hashtable.py  # 34/40 shared, unique cells per notebook
py -3 analysis\deepseek\an524_filehash.py   # file-level hashes (metadata differs)
py -3 analysis\deepseek\an524_testcomp.py   # 400 molecules, 1213 spectra, 276 all-positive
py -3 analysis\deepseek\an524_s1check.py    # roma AN2 + 1 line == kozy AN2 (exactly one line)
```

Machine-checkable claims in this report:

| claim | check |
|---|---|
| all six notebooks share the same 34 cells | `an524_hashtable.py` |
| `xuch` and `mize` add 0 code cells; `kozy` and `roma` add 1 each | `an524_hashtable.py` |
| `roma` AN2 and `kozy` AN2 differ by exactly one line | `an524_s1check.py` |
| weak ≤ 276 (mode condition) | `an524_testcomp.py` |
| S1 = `roma` notebook with one line changed | `an524_s1check.py` + the index/hash table |
