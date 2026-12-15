**NO-GO. Arm c is an audit, not a lever.** Enabling it literally is an exact 0.000 (it asserts before writing), and enabling it *as intended* (revert the VT×analog merge's rank-1 promotion) prices at **−0.013 for ~10 lists** (range −0.004…−0.039), with every measurement negative and indistinguishable from a blind same-shape swap. Do not spend a board slot on it.

## 1. What cell 41's arm c is

Cell 41 of `kaggle/p531wcap` (lines 14–20, 247–259, 273, 290–297) runs three "arms" and ships one:

```
for arm in ('a', 'b', 'c'):        # 247
    if arm == 'c': e, s = _c2_layer20(final, work, key, S, deadline)
sel = fires[C2_ARM] + [b non-weak][:30] + [b weak][:30]      # 273, C2_ARM='a'
```

`_c2_layer20` is audit-only. It lists molecules where
`submission_before_agree.csv` rank 1 ≠ `submission_pre_overlay.csv` rank 1 (the VT×analog agreement merge changed the leader), the two leaders carry **different metric keys**, and the final list's leader is still not the pre-merge leader. Its output is counts (`pre_file, post_file, r1_changed, same_key, switched, eligible, fired`) that feed `audit['overlap']['ac']` (line 268) and nothing else. The three run every kernel, so the *condition* is computed on every submission, arm a or not.

The arm-c entry's fields are `{mid, lead = p[0] (pre-merge leader), chal = L[0] (final leader), final_is_agree, pre_rank_final, neural_scored, neural_for_pre}`.

**It has never been on the board.**
- All 91 notebooks in `kaggle/` that set `C2_ARM` set it to `'a'` (script `work/t13a_grep_arm.py`). `wa25`/`wca` differ only in `C2_CAP`.
- No `c2c_real_audit.json` or `c2c*` audit exists anywhere in the repo; the only `c2*_real_audit.json` files are `c2a` (plus the repro below).
- The wcap lineage (0.527 → 0.531 arm a → 0.535 arm b non-weak → 0.539 arm b weak → 0.543 caps 15→30) has no arm-c step.

## 2. Literal enable = exactly 0.000, and a lost audit

Change `C2_ARM = 'a'` → `'c'` (cell 41 line 19; line 20 already maps `c: 25`) and the cell dies:

- `_c2_layer20` only admits entries where `L[0] != p[0]` **by construction** (`r1_changed`), i.e. the promoted candidate is at rank 1 and the pre-merge leader is not.
- `_c2_swap` (line 295) asserts `L[0] == lead`, where `lead = e['lead'] = p[0]`. Every arm-c entry violates it → `AssertionError`.
- The assert sits at line 297, i.e. **after** `picks` is built and **before** `sub.to_csv` (317) and before the audit dump (308). So: submission untouched, no `c2c_real_audit.json`, only `[c2] unexpected error: submission.csv left as the 0.527 wrote it` on stdout (module guard, 330–337), fail-closed by `IS_RERUN`.

Reproduced on a 3-molecule fixture of real r5 SMILES (`analysis/deepseek/t13a_repro.py`, output `work/t13a_repro.json`):

| run | result |
|---|---|
| `C2_ARM='c'` | `AssertionError(('m_001', <pre-merge leader>, <final leader>))`, `submission_changed: false`, **no audit file** (`audit: null`) |
| `C2_ARM='a'` | clean, `reason: "arm a: no molecule fired"`, `stats.c = {r1_changed: 3, switched: 2, eligible: 2, fired: 2}` |
| `C2_ARM='b'` | clean, no fire |

Note the control: the arm-c branch did compute 2 eligible molecules on the fixture, so this is not "no candidate"; it is a move with no legal action behind it.

**Price: 0.000 exactly** (real rerun and commit alike). Not a tie — a non-run that also deletes the one free readout it would have produced.

## 3. As intended = negative, and not expressible as a one-line change

The only action that matches the name "enable arm c" is: *put the pre-merge leader back at rank 1 and demote the merge-promoted leader to rank 2*. That is the inverse of what cells 33/35 ship (`AGREE_ON=True`, `AGREE_W=0.5`, `AGREE_DIRECT_TAU=0.80` in every kernel).

r5 direct replay is impossible: `analog_neighbors/identity/testq` and `an_slots_*` cover 0/116 clean keys (script `work/t13a_probe2.py`); there are no r5 VT lists. So I priced the move on the nearest r5 stand-in for "an outside signal took rank 1": the pool-popularity channel `nnpop = neural z-sum + 0.25·z(pop)` speaking over the neural-only fusion (`analysis/deepseek/t13a_price2.py`).

116 r5 clean lists: **26** have a pop-promoted leader ≠ neural-only leader. On those, the pop leader is right **30.8%** of the time (base 26.7%), and the neural-only leader it displaced is truth at its own rank 1 **0/26** — the outside signal is *right* here, which is why reverting it loses.

| move (r5, 116 clean) | fires | fix | hurt | units | md5 halves | jitter mean / p95 | p(jitter ≥ observed) |
|---|---|---|---|---|---|---|---|
| revert to neural-only leader, top-10 by margin | 10 | 0 | 4 | **−1.667** | −1.000 / −0.667 | −1.209 / +0.167 | **0.757** |
| same, cap 25 (cell 41's `C2_CAP` for c) | 25 | 0 | 10 | **−4.333** | −1.667 / −2.667 | −2.811 / −0.917 | **0.906** |
| same, all 26 disagreeing lists | 26 | 0 | 10 | **−4.333** | −1.667 / −2.667 | −3.023 / −1.000 | 0.884 |

500 jitter draws, same shape (rank k → 1, rank 1 → 2) on random lists preserving the rank mix. Sign is negative in both halves and in every variant; **p ≥ 0.76 means the condition carries no rank-1 information** — a blind swap of the same shape does as well or better.

Per-fire price is stable across all three: **−0.167 MRR units ≈ −0.33 bench flips ≈ −0.36 public flips ≈ −0.0014 board per list** (u = 0.0040, 116 bench ≈ 125 public).

Cross-checks, all pointing the same way:
- **Board anchor, opposite move.** `p531a1` = analog answer → rank 1 on its 10 most confident analog-eligible lists (lib < 0.825): **−0.012**, i.e. −0.0012 per list — the same per-list cost for the *reverse* occupancy of that one slot. The fused leader is right; whoever you put there instead, you lose ~1.2–1.4 milliboard per list.
- **Board anchor, channel total.** `r12_ablate`: analog channel + agreement = **+0.003** (0.512 → 0.517). Arm c gives that reward back; it cannot exceed the channel's own worth.
- So the honest bracket is **−0.003 (revert only the rank-1 slice of a +0.003 channel) to −0.014 (r5 direct proxy at 10 lists)**, both ≤ 0.

Reach is the one number nobody has. The analog channel's population is 290/400 (p524 audit), but lists where it may legitimately hold rank 1 are ~10 (a1's post-guard eligible). **Arm c has no confidence gate** — it fires on every eligible list in submission order — so it is a1's aggressive move *without* a1's selection, which is strictly worse than a1's measured −0.012.

Discarded, for the record: the same revert priced against the plain sanpier order reads +12.5 units (p 0.0005), but only because that base's leader is truth 1.7% of the time. Demoting a broken leader is not evidence; the production-like base matters and it says no.

## 4. Two ideas (both rejected)

**Idea 1 — literal enable.** Change: `kaggle/p531wcap/casmi26-p531wcap.ipynb` cell 41, line 19 `C2_ARM = 'a'` → `C2_ARM = 'c'` (nothing else; line 20 already gives 25).
Price **+0.000 exactly** (assert at 295, before any write; verified on fixture and by code path).
Risk: the slot buys zero score and zero information; you also lose the audit file. Real risk is a **later "fix"**: dropping the assert (295) turns this into the blind swap paid above, and dropping line 280's key assert lets a same-key isomer swap through.

**Idea 2 — the intended revert as a real cell 42 after cell 41.** Change: dump the agreement state in cell 35 (`{mid: [(key, pred)]}` for the merge's bonus keys) plus keep `submission_before_agree.csv`; then in a new cell 42, for lists where `submission.csv` rank 1 ≠ `submission_before_agree.csv` rank 1 with different metric keys, rank by pred margin, take the top **10**, and write `[pre_merge_leader, current_leader, ...]` (the `_c2_swap` body with `lead`/`chal` reversed).
Price **−0.013** at R = 10 (per-fire −0.0013; range −0.004 at R = 3 to −0.039 at R = 30), p ≈ 0.76 vs blind, halves both negative.
Risk: three new dependencies (two dumps, one new cell), no r5 replay of the actual VT/analog population available, and the cost is proportional to a reach you cannot measure before the run. It is also the only idea here whose worst case (−0.039) is bigger than any single win on the board.

## 5. What to do instead (costs nothing)

`stats['c']` and `audit['overlap']['ac']` are written by **every** real rerun of the base kernel with arm a still enabled (line 268), because the `for arm in ('a','b','c')` loop is unconditional. The next GPU/hidden rerun of `p531wcap` therefore reports `stats.c.eligible` — the exact arm-c fire count and its key mix — **for free, with no board slot and no code change**. Read it, and only if that number is large *and* someone has a confidence gate for it does this idea deserve a second look. Until then, arm c's value is the audit it already produces, and its price is 0.000 at best.
