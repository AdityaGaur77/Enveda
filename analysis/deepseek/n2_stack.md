GO

# N2 stack of winners (12-11)

Builder: `analysis/deepseek/n2_stack_builder.py` — tested on {sib,net,pst,isv} and {r2d,isv} (+ a 6-rule stress stack). Nothing pushed. It reads `kaggle/p531r2b` + `research/r1211|r1213` sources and writes only under `analysis/deepseek/work/`.

## Defaults rejected

- **Merging cells out of the already-built probe notebooks.** Rejected: the probes' bases have drifted (p531max's cell 41 is r2x's, its SIB lacks the guard the stack needs), so a merged cell would silently import another stack's state. The builder rebuilds every rule from `research/*.py` + base r2b and uses the probes only as byte-equality witnesses (14/14 reproduce).
- **A per-stack if/elif build script** (the build_1211.py style). Rejected: every new winner would need a code change. Here a stack is one command line; the rules are a table, and the cell order is canonical, not caller-dependent.
- **A new shared "fired-lists" registry** so swap cells never double-fire. Rejected: the repo already has that idiom — compare the current rank 1 against `submission_pre_c2probe.csv`, which is exactly what NETSWAP (and ISV) do. The minimal SIB fix reuses it; no new shared state exists.

## 1. The rules, exactly

Base = `kaggle/p531r2b` (43 cells; cell 41 = r2b swap, cell 42 = v66ag proof). "mid" = molecule_id, "chal" = challenger SMILES.

| rule | cell/index | code it adds/changes | lists it can touch | skip logic | cap |
|---|---|---|---|---|---|
| **r2d** | cell 41, 2 replaces | (a) vote record + threshold: `globals().setdefault('_C2_NV',{})[(mid,c)] = votes` and `sum(x>y ...) < (3 if arm=='b' else 4)`; (b) sel: non-weak arm-b part `[:15]`→`[:30]` | arm a ICE-blind (chal = best-agreed same-formula) + arm b ICE-covered **non-weak** (chal = rank 2, fused>0) | lib_max≥0.825, leader/chal unscored, leader key None, weak (for the 30-part) | a 15 + b 30 |
| **r2w** | cell 41, 1 replace | sel += `[x for x in fires['b'] if weak is True and mid not in sets[C2_ARM]][:15]` | r2b's sets **+ weak ICE-covered** (chal = rank 2, strict 4/4) | same lib/scoring guards; dedup vs arm a and the non-weak part | a 15 + b(non-weak) 15 + b(weak) 15 |
| **r2x** | cell 41, both replaces above | r2d + r2w in one cell | union of the two | weak stays 4/4 (3/4 on weak breaks 7 right leaders, v69) | a 15 + 30 + 15 |
| **isv** | **new cell at 42** (after 41, before proof; +ds `ditygr/casmi26-isdb-lotus-pack`) | ISDB-LOTUS rank-1 vote: leader has NO ISDB spectrum in the query's ion mode, chal = rank 2..5, same formula, other metric key, cos≥0.30, e160 z near-tie (dz 1.0) | non-lib lists whose leader is outside ISDB/LOTUS | lib≥0.825, leader covered, no chal, `_C2_BAD`, **lists whose rank 1 differs from `submission_pre_c2probe.csv`** (skips cell-41 swaps) | 15, ranked by cosine |
| **sib** | appended cell | 1<->2 swap when rank 2 is a near-twin (Morgan Tanimoto≥0.70, s2>s1+0.20) of an enveda-np-example and rank 1 is not | lib<0.825, len≥2 | (stack copy) **+ guard: rank 1 != pre-c2 rank 1** | 30, by margin |
| **net** | appended cell | 1<->2 swap from linked test molecules (modified cos≥0.60, ≥6 peaks, precursor shift>0.5 Da): DER (additive edit of the partner's rank 1) or SIM (Tanimoto≥0.6, gap 0.2) | linked lists, lib<0.825 | **built-in guard: rank 1 != pre-c2 rank 1**, lib≥0.825 | 30, link order |
| **pst** | **cell 34**, inside the lzma+b85 blob: `vt_runner.py` gets the PS-T block before `vc._PS = dict(...)`; cell sha256 swapped | confident test molecules (library_max≥0.825) lend their consensus spectra to pool parents whose `score_key` equals their rank 1 (`PST:<key>` parents added to `_lib`/`_pk`) | VT parent-spectrum term only — runs **before** every swap rule, shapes the lists all of them see | own try/except: plain PS kept on any error; parents already having a spectrum (`_pk`) skipped | none |
| **neon** (r2c) | appended packed cell (zlib+b64, 25 KB) + ds `cosmorin/casmi26-neon-3neural-scorers` | 12-arch Hybrid Z-RRF fusion **re-sorts ranks 2-25**, strict KEEP1 (asserts rank 1 unchanged) | lists with lib<0.80 and ≥3 candidates | lib shield, session guard 8.75 h, fail-closed | none (all eligible tails) |

## 2. Conflicts when stacked, and the minimal fix for each

**C1 (the known one): SIB after ISV does not skip lists ISV already swapped.** Confirmed in the built p531max (selftest: `p531max cell 44 SIB lacks the stack guard` → PASS means the conflict is real there). After ISV, SIB's rank 2 is the demoted old leader; if it is an example twin SIB would swap it back, an interaction no rule was priced on. **Fix (in the builder's SIB only, 2 hunks):** the NETSWAP guard — read `submission_pre_c2probe.csv` and skip `(mid in c2 and c2[mid] != L[0])`. Inert when cell 41 didn't fire (file absent), and on the v69 bench SIB has 0 fire overlap with r2b (R4_SIBCHECK), so the priced 7 fires are unchanged; it only removes unpriced action. Side benefit: SIB↔NET order becomes safe both ways.

**C2: two cell-41 variants in one stack** — r2d/r2w/r2x rewrite the same anchor strings; the second edit fails (`count==1` assert) or stacks nonsensically. **Fix:** the builder collapses {r2d,r2w}→r2x (r2x *is* r2d+r2w, weak kept at 4/4) and rejects any other variant pair with the reason.

**C3: cell-index shifts when ISV is present** — the proof cell moves 42→43, appended cells start at 44. Any hard-coded "append at 43" breaks. **Fix:** only ISV uses a fixed index (42, matching p531isv); appends always go to `len(cells)`; `verify()` asserts the exact layout (which marker sits at which index) after every build.

**C4: `submission_pre_c2probe.csv` missing** — written only when cell 41 actually fires in the rerun. If absent, the ISV/SIB/NET guards are inert — correct, because nothing upstream changed. Not a bug; documented so nobody "fixes" it by creating the file.

**C5: shared globals.** `_C2_E160_STATE` (writer: e160 cell 35; readers: cell 41, ISV at 42, NEON bridge) — all readers run after the writer, no conflict. `_C2_NV` — cell-41-internal (r2d/r2x only). `_weak_group` (cell 38) — read by cell 41's weak flags; the builder never touches cells 0-40 except 34. Name collisions between appended cells: none (each rule uses its own prefix `_sib*`, `NET_*`, `_isv*`, `_APB*`/`_nz`); NEON execs into globals and shadows np/pd/torch but runs last, after every cell that could care.

**C6: dataset_sources** — ISV needs `ditygr/casmi26-isdb-lotus-pack`, neon needs `cosmorin/casmi26-neon-3neural-scorers`. Builder merges (dedup, order-preserving) into r2b's list; verified equal to r2b ∪ needed packs.

**C7: the 1 MB notebook limit** — full stack = 995,291 B with indent=1; a seventh rule would cross it. **Fix:** builder auto-compacts (markdown sources emptied + `separators=(',',':')`, the r2c recipe) when the dump ≥ 999,500 B, then asserts < 1,000,000.

**C8: same-list double swaps across rules.** With canonical order 41 → ISV → proof → SIB → NET → NEON, at most one rank-1 change per list: ISV skips cell-41 swaps, SIB (patched) skips cell-41+ISV swaps, NET skips everything above, NEON is KEEP1. The three appended cells also guard on rank-1 identity, not on "my rule already fired here", so no rule can re-fire on another's list.

**C9: order effects (kept, not "fixed").** PST inside cell 34 necessarily runs first and changes the lists every later rule sees (each probe was priced on its own pipeline run — that residual drift is what the board judges, not something a builder can remove). ISV sits at 42 exactly as in p531isv. SIB before NET (NET's guard then skips SIB's swaps; with the C1 fix the reverse order is also safe, but p531sn's order is kept). NEON last, so its tail re-sort cannot change the rank-2 candidate SIB/NET were priced on, while KEEP1 protects every earlier rank-1 win.

**Also noted:** r14_pick's tail model is not valid for r2c (neon re-sorts ranks 2-25) — if the final pick uses that math, exclude neon stacks from it.

## 3. The builder and the tests

`python analysis/deepseek/n2_stack_builder.py <rules...> [--name N] [--slug p531stk]`; `--selftest` = 14 read-only byte-equality checks (all PASS): the three cell-41 variants, ISV/NET/SIB/neon cells, p531sn's pair, the packed neon cell, my PS-T port reproducing p531pst's cell 34, p531max == r2x+ISV, and the C1 conflict demonstrated in p531max.

Built (never pushed), id `ditygr/casmi26-p531stk-cpu`, no id_no, all dataset_sources, every code cell compiles (incl. the cell-34 inner runner and the unpacked neon cell):

- `work/stack_sib_net_pst_isv/` — 46 cells, 969,430 B; cell 34 patched, cell 41 = r2b, ISV at 42, SIB(guarded)+NET appended. Independent re-check: 11/11 PASS.
- `work/stack_r2d_isv/` — 44 cells, 955,878 B; cell 41 = r2d, ISV at 42. 8/8 PASS.
- `work/stack_full/` (extra stress: r2x,isv,sib,net,pst,neon) — 47 cells, 995,291 B, no compaction needed. 12/12 PASS.
- Edge cases exercised: `r2d r2w` → collapses to r2x (built `work/stack_r2d_r2w/`, cell 41 byte-equal to p531r2x's); `r2x r2d` and `sn`/`max` rejected with the reason.

Metadata keeps r2b's `enable_gpu: true` + T4 shape (the scoring run is a GPU run; the `-cpu` id is per the task). For a repo-convention CPU twin, run `kaggle/p500/make_cpu_kernel.py` on the dir — it inserts the nvidia-smi stand-in (indices shift +1) and flips the GPU flag.

## 4. What the builder does not fix

Stack prices are additive only by assumption: each rule's number came from its own probe run (and web1208/v69 prices carry the known final-checkpoint leak caveat, 08:00Z), so the stack's true value is the board's call, not the builder's. PST drift (C9) and any hidden-set overlap between rules' fire sets are real and unpriced. The guards make the stack mechanically safe (no double flips, no lost swaps); they cannot make it additively profitable.
