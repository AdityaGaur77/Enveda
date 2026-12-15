GO

T12_TIE — why r2x/wlg/wa25 tie r2w at 0.539, what can still move public lists, and the one change worth a slot. Base for all ideas: kaggle/p531r2w (0.539). No push, no submit, kaggle/ untouched.

## Defaults rejected

1. Scaling bench fire rates linearly onto the public subset (the obvious estimate). Rejected: the v69/web1208 rates are leak-inflated (all 195 bench molecules are in the final checkpoints' training data), and the r5 rates come from a different population (15/15 weak fires neutral there vs +1 flip on the board). I calibrated on the board deltas themselves and used the leak-free r5 counts only as bounds.
2. Proposing another swap knob (cap 40, guard 0.95, 2-of-4 votes) to "reach more lists". Rejected: the board just measured all four knob directions at exactly 0 public rank-1 changes (r2d, r2x, wlg, wa25); the gates bind, not the knobs.
3. Ranking untested levers by their best offline unit price. Rejected: benches misprice reach, not just sign (the xf proxy prices arm b at 0/50 fires while the board paid +0.004 for that arm). Ranked by structural public reach: how many of the ~125-133 public lists the lever can touch at all.

## 1. The unit: one public rank-1 flip = +/−0.004

Public ≈ 1/3 of 400 (cell-41 comment; TASK_T12_PICK). Tie-averaged MRR@25 moves by u = 0.5/N per net rank-1 flip. The 12 pure rank-1-swap cells pin u: 0.531 → +1u → 0.535 → +1u → 0.539, and the two independent 3-flip stacks land exactly at −3u (sn 0.523 = 0.535 − 0.012; max 0.527 = 0.539 − 0.012) → **u = 0.0040 ± 0.0002, N ≈ 125 ± 7 public lists**. Every pure swap-cell delta on the board is an integer number of these flips; stage-offs that also move tails (co3, n1, st) are the approximate ones:

| cell | score | flips vs parent | read |
|---|---|---|---|
| p531s | 0.531 | +1 vs 0.527 base | arm a (sanpier's own swap) |
| r2b | 0.535 | +1 | + arm b non-weak 4/4 cap 15 |
| r2w | 0.539 | +1 | + arm b weak 4/4 cap 15 |
| r2d | 0.535 | 0 | r2b + 3/4 non-weak, cap 30 |
| r2x | 0.539 | 0 | r2w + the same r2d part |
| wlg | 0.539 | 0 | r2w + lib guard 0.825→0.90 |
| wa25 | 0.539 | 0 | r2w + arm-a cap 15→25 |
| isv | 0.535 | 0 | r2b + ISV |
| sib | 0.531 | −1 | r2b + SIB |
| net | 0.527 | −2 | r2b + NETSWAP |
| sn | 0.523 | −3 | = sib + net (−1−2) ✓ |
| max | 0.527 | −3 | = r2x + isv + sib + net (0−1−2) ✓ |

Two independent 4-cell chains close exactly (sn, max). For the pure swap cells the model is not an approximation; it is how this board moves.

## 2. Why r2x/wlg/wa25 tie r2w exactly

A swap fires only on the AND of {ICE-covered, lib < guard, same-formula challenger in the top 25 with a different metric key, 4/4 neural unanimity, fused > 0, cap}. The board bounds how many public lists that AND ever produced: r2b's and r2w's entire additions are +1 flip each, so each arm fires on only ~1-7 public lists (net +1 each; the leak-free r5 profile is 7 fires 4 fix/3 neutral = +2.0 units, so public sits at the low end of that range). Widening one AND-term can only add lists that fail a different term — and each tweak's marginal band is empty or hostile on public:

| probe | added band | fire-count evidence | est. public rank-1 changes vs r2w |
|---|---|---|---|
| r2x | 3/4-vote fires on non-weak covered lists; non-weak cap 15→30 | Leak-free r5 (n1_leakfree_san): 3/4 adds 2 fires on 116 lists, 0 fix/0 hurt, 0.00 units. Leaky v69 said +12 fires 6/0 — the leak inflated exactly this arm. Mechanism (A_FOR_MAIN): V10 and V9 fail together (0/27 counterexamples), so a 3/4 fire = outvoting V10-or-V9 = the weakest agreements. Cap: public non-weak fires ~1-7 ≪ 30, never binds. | 0-2 gross, ~0 net. (An exactly cancelling rescue+break pair would also display 0.539; r5's 0-fix record makes it <50%. Either way net 0, measured twice: r2d vs r2b and r2x vs r2w.) |
| wlg | lists with library_max in [0.825, 0.90) | Unpriceable leak-free (r5 has no library_max). Anchors: all 12 visible commit molecules are lib 1.0 and 11/12 of their leaders are RIGHT; with the guard open, arm-b 4/4 fires on ~40% of covered library lists (commit audits: 5/11, 4/11) — i.e. in the added band the rule fires often and against right leaders. | 0-3 gross, 0 net. Any marginal fire lands on a library-right leader → expected ≤ 0; the exact tie says no net flip happened. |
| wa25 | arm-a selections ranked 16-25 by margin | Arm-a eligible is small everywhere it was measured: 2/60 non-weak bench lists (1/1); arm a's whole public history is +1 flip (0.527→0.531). Cap 15 never bound publicly, else some ±0.004 would have shown. | ~0. Almost certainly an exact no-op on public. If arm-a eligible is 16-25 on the full 400, the extras are private-only AND margin-ordered (the weakest agreements), so expected value ≤ 0 there too. |

The punchline: the swap family's total public footprint is ~3 flips out of ~125-133 lists (arm a +1, non-weak +1, weak +1, every knob 0). The family is not merely "exhausted" — its reachable set on public is nearly empty. Same conclusion for private: r2x/wlg/wa25 are near-copies of r2w off-public as well (3/4 marginal fires, library band, arm-a ranks 16-25 are each a handful of lists at ~0 expected value). For T12_PICK: P(private > r2w) for all three tied probes is driven almost entirely by the shared r2w flips, not by their own deltas.

One caveat on observability: no real-rerun (hidden-set) audit exists locally — the only c2a_real_audit.json files in the repo are commit-mode dry runs on the 12 visible library molecules, guard open. All public fire counts here are board-calibrated bounds, not kernel-read counts.

## 3. Is there a lever that changes public lists at all?

Yes — everything outside the swap gates does, and every one that was tried moved the score DOWN:

| lever (board-tested) | delta | flips (u = 0.004) |
|---|---|---|
| E1 group vote | −0.067 | ≈ −17 (also moves tails) |
| VT overlay off | −0.037 | ≈ −9 (also moves tails) |
| N1C off | −0.010 | ≈ −2.5 (also moves tails) |
| deep outsiders 2/4/6 | −0.013 | ≈ −3 |
| analog→rank 1 | −0.012 | ≈ −3 |
| NETSWAP | −0.008 | −2 (pure rank-1 cell) |
| co3 / fl2 weak tail fills | −0.007 each | ≈ −1.75 each (tails) |
| SIB | −0.004 | −1 (pure rank-1 cell) |
| pos / fa | −0.004 | −1 each |
| r2b / r2w additions | +0.004 each | +1 each |

Three families have proven public reach: stage on/off (VT, N1C, the swap arms themselves), list-order/fusion changes (e160 reranks 2-25 on every list — n_5p_reranked 12/12 even on the 12 visible), and candidate-set changes (fills/outsiders). Every candidate-set change tested (co3, fl2, dpt, dp, a1, sib, net, isv) tied or lost. Every fusion/scorer-level test is still pending (tnw/tnc) or unowned (weights = T12_WEIGHTS). The public MRR mass the levers could still chase, from the leak-free buckets: truth absent from list ≈ 74% of r5 (all cheap routes closed), wrong-formula leader ≈ 15% of lists, truth sitting at ranks 2-25 ≈ 26% of r5 lists (r5 diag: 30/116 present, 12 at 2-5, 16 at 6-25), tails everywhere.

## 4. The 3 untested levers with most public reach

1. **Change the e160 scorer set / fusion weights (add a 5th z-member, replace V11, re-weight).** Reach: the fused order defines ranks 2-25 on every list and the margins that arm the swap — the only lever that structurally touches ~all ~130 public lists, rank 1 included on near-ties. Status: the V11→V11-TNP slot swap is already on the board (tnw/tnc, scores pending; r5 price −0.33 units, test −0.04 → expected ≤ 0); the 5th-member add and weight variants are T12_WEIGHTS's scope. This is listed for completeness of the map, not as my idea.
2. **A non-saturated formula arbiter for the 14.8% wrong-formula leaders (MIST-CF-class, or frag_new pointed at the runner-up formula's best candidate).** Reach: ~20 public lists have a wrong-formula rank 1; ~9-11 have the truth formula present in the sampled union (promotable); oracle ceiling +7.94 units/50 ≈ +0.041 board-equivalent (r15_xf) — the largest untested rank-1 prize left. Everything cheap is dead: the subformula explanation score identifies the truth formula 45% vs the incumbent's 85% and the ppm veto fires 0 times; a learned ranker is popularity in disguise. Needs a real model plus the 108-window frag_new pre-check before any cell exists. Unpriced; 2 days to deadline; the mass-degenerate-explanation mechanism r15_xf found may persist. Parked, correctly.
3. **r2c = cosmorin neon17 12-arch KEEP1 ranks 2-25 fusion appended after the swap cell.** Reach: re-fuses the tail on every list where its 8 self-trained architectures disagree with the 6-model fusion (public twin on the 0.531 base: 0.532 = +0.001, tails only). Strict KEEP1 with hard asserts (`order[0] == 0`, final `r1_moved == 0`), fail-closed, library shield lib < 0.80, reads _C2_E160_STATE so it must run after cell 41 — appended last is correct. Built on r2b, never submitted; the dataset (cosmorin/casmi26-neon-3neural-scorers) is already in p531r2c's metadata. Zero rank-1 risk, provably changes most public submissions' content, and is the only built-but-untested cell left. Lower-reach honorable mentions, rejected: SITE gate-neutral inside VT (~5-10 public lists via the c1 gate; skeptic priced −0.002..+0.001), p531cf confidence-ordered cap (~0 public reach by the wa25 argument), deep same-formula outsiders at 6-12 (bucket is 31% of misses but every deep promotion lost: rank-3 1/4, DER-deep 2/8, a1 −0.012, RIGID halves disagree, dp −0.013).

## 5. Idea 1 (the only exact change worth a 12-12 slot): p531r2w + neon17

**Exact change.** New kernel dir kaggle/p531r2cw = kaggle/p531r2w with the packed neon17 cell appended after cell 42 (the swap at cell 41 runs first; KEEP1 protects its +2 flips). Build script (run from repo root; pattern = build_1211.py `insert()` verbatim, base swapped):

```python
# kaggle/tools/build_r2cw.py
import json, os, shutil, zlib, base64
_c = json.load(open('research/r1211/cosmorin/how-to-reach-silver-casmi26-0-532-reproduction.ipynb', encoding='utf8'))
NEON = ''.join([x for x in _c['cells'] if x['cell_type'] == 'code'][39]['source'])
assert NEON.startswith('# Bridge _C2_E160_STATE'), NEON[:60]
NEON_PACKED = ("import zlib as _nz, base64 as _nb\n_NEON_Z = '" + base64.b64encode(zlib.compress(NEON.encode('utf-8'), 9)).decode()
               + "'\nexec(compile(_nz.decompress(_nb.b64decode(_NEON_Z)).decode('utf-8'), 'neon17_cell', 'exec'), globals())\n")
shutil.rmtree('kaggle/p531r2cw', ignore_errors=True); shutil.copytree('kaggle/p531r2w', 'kaggle/p531r2cw')
src = [f for f in os.listdir('kaggle/p531r2cw') if f.endswith('.ipynb')][0]
p = f'kaggle/p531r2cw/{src}'; os.rename(f'kaggle/p531r2cw/{src}', p)
nb = json.load(open(p, encoding='utf8')); compile(NEON_PACKED, 'p531r2cw', 'exec')
nb['cells'].append(dict(cell_type='code', execution_count=None, metadata={}, outputs=[], source=NEON_PACKED.splitlines(keepends=True)))
for c in nb['cells']:
    if c['cell_type'] == 'markdown': c['source'] = []
json.dump(nb, open(p, 'w', encoding='utf8'), separators=(',', ':'))
md = json.load(open('kaggle/p531r2cw/kernel-metadata.json')); md.pop('id_no', None)
md.update(id='ditygr/casmi26-p531r2cw', title='casmi26-p531r2cw', code_file='casmi26-p531r2cw.ipynb')
ds = md.setdefault('dataset_sources', [])
if 'cosmorin/casmi26-neon-3neural-scorers' not in ds: ds.append('cosmorin/casmi26-neon-3neural-scorers')
json.dump(md, open('kaggle/p531r2cw/kernel-metadata.json', 'w'), indent=1)
sz = os.path.getsize(p); assert sz < 1_000_000, sz
print('p531r2cw', sz, 'ok')
```

Then push GPU (main/user): `PYTHONUTF8=1 kaggle kernels push -p kaggle/p531r2cw`. The notebook finds the pack by recursive glob (the ISV-proven pattern); no cell-41 edit, so the tied r2w behavior is byte-preserved upstream of the new cell.

**Price.** Public twin of this exact cell on the 0.531 base: 0.532 (+0.001, tails-only). On r2w: expected public 0.000..+0.001; private −0.002..+0.002. No leak-free price exists (neon scores were never computed on r5) — the twin is an anchor, not a measurement, and that is the honest gap. What the price buys under the T12 medal math (unrounded-score ranking, copies time-ordered): a variant that provably differs from r2w on most lists at ~0 expected cost is free P(private strictly > r2w) upside for the second final-pick slot.

**Risk.** (i) The tail reorder can bury a weak-list truth — the co3/fl2 −0.007 precedent was candidate INSERTS, neon only reorders existing members, and the twin's +0.001 bounds the effect small; KEEP1 asserts make rank-1 risk exactly 0. (ii) New dataset dependency and 12-arch inference runtime inside the 9 h budget — the cell is session-guarded and fail-closed (on error or timeout the submission is left unchanged), and the cosmorin kernel ran inside budget on a heavier base. (iii) Commit-mode smoke: the cell asserts KEEP1 on the 12 visible lists — already exercised in p531r2c's compile checks.

## Idea 2: none — do not spend the remaining slots on this family

All four knob directions are now measured twice at exactly 0 public flips (r2d/r2x; wlg/wa25), and their private deltas are a handful of margin-ordered fires at ~0 expected value. The formula-arbiter lever has no cell to write until the frag_new 108-window pre-check runs (analysis, no slot); the scorer-set lever is already in flight (tnw/tnc) and owned by T12_WEIGHTS. Read wcap/tnw/tnc first: if wcap (weak cap 30) ties while changing lists, it stacks with this idea as a second diverifier; if tnw moves the board, the fusion lever reopens above everything here.

## Files

- Analysis inputs: n1_leakfree.md + work/n1_leakfree_san.json (leak-free fire counts, cap-binding, weak 15/15 neutral), r15_xf.md (wrong-formula state), research/r1212/A_FOR_MAIN.md (V10/V9 co-failure; buckets), research/r1210/ROUND_2026-12-10.md (medal math, design rule), work/runlogs/*/c2a_real_audit.json (commit-mode only), analysis/outside/p531s_decoded/cell_41.py + cell_37_dec0.py (gates, KEEP1 fusion), kaggle/tools/build_1211.py (probe diffs, neon pack), HANDOFF.md (board scores, wlg/wa25/r2x definitions).
- Helpers written: analysis/deepseek/work/t12tie_dump.py (cell-41 knob diff), t12tie_neon.py (neon KEEP1 assert check), t12tie_ls*.py (audit inventory).
- Overlaps: T12_WEIGHTS owns lever 4.1 variants; T12_PICK owns P(private > r2w) — sections 1-2 give it the flip calibration and the near-copy result.
