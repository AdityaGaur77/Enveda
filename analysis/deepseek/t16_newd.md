GO — the r5-clean errors are one chemistry, not fourteen: **every** rank-2..5 miss on this bench is a same-formula pair, and four of them are the same molecule closed into a ring at ranks 2-5 while the open isomer sits at rank 1. A one-line rule on cell 41 that promotes a same-formula, ≥5-fewer-rotatable-bond candidate **when cross-phys (CP) ranks it #1 inside the list** fires on 4/116 lists, fixes 3, hurts 0, fires **0/31** of the correct rank-1 lists, is worth **+1.7500 units** (md5 halves +1.00/+0.75, 2,000-draw jitter p_ge 0.0005), and is stable for every threshold 3..6. Relaxing the guard to "CP #1 **or** 2 of 4 models put it #1" adds exactly one list per order and takes it to **+2.2500**.

# T16_NEWD — error anatomy on r5 clean, and the one rule the errors actually support

Read: `BRIEF_1213.md` (incl. 19:00Z), `antialgorithm/SKILL.md`, `TASK_T16_NEWD.md`, `c13_b.md`,
`t16_slots.md`, `t16_pick.md`; all 43 cells of `kaggle/p531wcap/casmi26-p531wcap.ipynb` (cell 41 dump,
cell 37 decoded). Bench = the 116 r5-clean lists **as wcap's own cell 41 delivers them**: cell 41's text is
exec'd verbatim with `_C2_LAMS_5 = (0.0,.48,.22,.16,.14)` and a dummy `_ice_out`/`_gl_out` (r5 has no
ICE/GL; it carries only `[M+H]+` 105 / `[M-H]-` 35), so the four-neural `fused` margin is the shipped one,
then wcap's 4 nnpop / 33 san delivered swaps are applied from `work/t16_slots.json`. Both orders are
priced; `nnpop` is the c13_b_parity headline, `san` corroborates. Every price below exec's the *shipped*
appendix text (`work/t16_newd_rb_cell.py`), not a re-implementation, and every price carries a 2,000-draw
control of the same number of random **same-rank** swaps.

Base, after wcap: nnpop rank 1 = 31, rank 2-5 = 14, 6-25 = 13, absent = 54 (t=1: 31); san t=1 = 5,
band = 9.

---

## 1. The errors, all of them

### 1a. nnpop (ship-like order), 14 lists

`formula` = same formula as the delivered rank 1. `truth rank v10/v9/cp/v11` = where the truth sits in each
neural channel's own order (1 = that channel's top pick). `#1` = how many of the four rank it #1.
`Δrot` = truth minus leader rotatable bonds (RDKit, default strict). `RB` = fires under Idea 1.

| list | truth rank | formula | adduct | truth rank v10/v9/cp/v11 | #1 | Δrot | family | RB |
|---|---|---|---|---|---|---|---|---|
| CHDGJSXGBVKFIF | 2 | same | [M+H]+ | 2/1/3/1 | 2/4 | −7 | ring closed | (Idea 2) |
| GZOVRZGXVKSWGW | 2 | same | [M+H]+ | 2/2/21/5 | 0/4 | −1 | same-formula isomer | |
| IODMEDPPCXSFLD | 2 | same | [M-H]- | 2/2/4/4 | 0/4 | 0 | same-formula isomer | |
| JKBXTXMXBDJJQA | 2 | same | [M+H]+ | 2/2/1/2 | 1/4 | −12 | ring closed | **fires** |
| MOBWRRIAIHYXLB | 2 | same | [M+H]+ | 8/10/1/2 | 1/4 | −6 | ring closed | **fires** |
| VAAPYECJHQQRAS | 2 | same | [M+H]+ | 8/2/5/6 | 0/4 | −2 | same-formula isomer | |
| YSNCVQPXJAIHHN | 2 | same | [M+H]+ | 2/1/2/2 | 1/4 | +2 | same-formula isomer | |
| AIKCUENREJQMNO | 3 | same | [M+H]+ | 6/7/6/9 | 0/4 | +2 | same-formula isomer | |
| ASRLBLHATMXGPC | 3 | same | [M+H]+ | 2/4/7/2 | 0/4 | −1 | same-formula isomer | |
| KQWFHQGMRAXFAJ | 3 | same | [M-H]- | 5/2/2/6 | 0/4 | −1 | same-formula isomer | |
| ORWQJKNRYUIFJU | 3 | same | [M+H]+ | 4/6/1/13 | 1/4 | 0 | same-formula isomer | |
| BPPDUZFXSHMETQ | 4 | same | [M+H]+ | 5/24/2/14 | 0/4 | 0 | same-formula isomer | |
| OHHAWMYRUPJTKQ | 4 | same | [M+H]+ | 6/6/1/2 | 1/4 | −8 | ring closed | **fires** |
| WWLFWVFVYAPDGW | 5 | same | [M+H]+ | 8/6/12/4 | 0/4 | −2 | same-formula isomer | |

### 1b. san (second order), 9 lists

| list | truth rank | formula | truth rank v10/v9/cp/v11 | #1 | Δrot | family | RB |
|---|---|---|---|---|---|---|---|
| AIKCUENREJQMNO | 2 | same | 6/6/6/7 | 0/4 | 0 | same-formula isomer | |
| CHDGJSXGBVKFIF | 2 | same | 2/1/3/1 | 2/4 | −7 | ring closed | (Idea 2) |
| JKBXTXMXBDJJQA | 2 | same | 2/2/1/2 | 1/4 | −12 | ring closed | **fires** |
| OHHAWMYRUPJTKQ | 4 | same | 6/6/1/2 | 1/4 | −8 | ring closed | **fires** |
| PGFQVSUSZHWQKV | 4 | same | 1/1/1/2 | 3/4 | 0 | same-formula isomer | |
| WUXSZVRSSSITPJ | 4 | same | 1/1/1/1 | 4/4 | +8 | same-formula isomer | |
| MLBROOJXUZKDHY | 5 | same | 1/1/1/1 | 4/4 | −8 | ring closed | **fires** |
| OYHPNVXZUBWKJE | 5 | same | 1/3/1/5 | 2/4 | −12 | ring closed | **fires** |
| YSNCVQPXJAIHHN | 5 | same | 2/1/2/2 | 1/4 | +2 | same-formula isomer | |

## 2. What the table says

- **All 23 band rows (14 nnpop + 9 san, 18 distinct lists) are same-formula pairs.** Not one is a formula or
  adduct miss: the delivered rank 1 and the truth share formula, adduct and therefore the identical mass
  term. Mass error, adduct, ICE and GL are structural no-ops for this whole bucket — which is why earlier
  arm-a/arm-b work (formula agreement + fused margin) can only ever see a *vote* difference, never a
  mass one. (Bookkeeping note: the cached `t16n_truthppm` `mass` column duplicates `prec` on 4 rows, so its
  ppm values there are the proton, not a measurement; irrelevant here precisely because every pair is
  same-formula.)
- **10 of the 14 are positional/stereo/tautomer isomers with no usable support**: 0-1 of the four models
  put the truth at their #1, and CP — the channel that decides most wcap swaps — ranks the truth 2-21 in
  nine of them, and #1 in the tenth (`ORWQJKNRYUIFJU`) where V10/V9/V11 all disagree. Any rule that
  promotes these is a coin flip;
  measured, the broad "CP says truth above leader" rule (`r_cp`, 55 fires on nnpop) is **−4.08 units**
  (3 fixes, 14 hurts), and "any model says above" (`r_above1`, 98 fires) is **−9.42** (4 fixes, 26 hurts).
- **The one family with real support is ring closure**: 4 of 14 (nnpop) and 5 of 9 (san) band errors are a
  molecule whose rank 2-5 form has the leader's formula but **6-12 fewer rotatable bonds** — a macrocycle,
  lactone or bridged/fused form against the open isomer — and in each of them CP is the channel that gets
  it (CP rank 1, or 2 of 4 at #1 for `CHDGJSXGBVKFIF`). This is the inverse of the usual "the models like
  the flexible form" failure: the scorer's atom-environment view cannot see the closure, so the open chain
  wins on fine detail while the constraining channel sees the ring.
- **Correct lists do carry the family, which is why the guard is the idea**: 3 of the 31 nnpop correct
  lists hold a same-formula candidate at ranks 2-5 with a ≥5 rotatable-bond drop (the largest is
  `WUXSZVRSSSITPJ`, Δrot −15, where CP's #1 is the delivered leader). Those 3 are exactly what an unguarded
  version of the rule breaks, so the family alone is 12 lists wide with 3 of them already right, and only
  the CP-#1 condition separates the two groups (§4).

---

## 3. Idea 1 — cell 41: same-formula ring-closure swap, CP-guarded

**Rule (one line).** On every delivered list that c2 did not move, if a candidate at list ranks 2-5 has the
**same molecular formula** as rank 1 with **≥5 fewer rotatable bonds** and **CP ranks it #1 inside that
list**, put it at rank 1 and the old leader at rank 2 (cap 15 lists, largest drop first).

**Cell index:** 41 of `kaggle/p531wcap/casmi26-p531wcap.ipynb` (append after the cell's trailer; cell 37 is
a base64+zlib blob and is not touched).

**Exact old text** (the cell's trailer; dump `work/t16_newd_c41_wcap.txt` L331-338, `compile()`-checked):

```python
if __name__ != 'c2_test':
    try:
        _c2_run()
    except Exception:
        _c2tb.print_exc()
        if not IS_RERUN:
            raise
        print('[c2] unexpected error: submission.csv left as the 0.527 wrote it', flush=True)
```

**New text** — that block unchanged, then `work/t16_newd_rb_cell.py` appended verbatim (120 lines; the whole
file is the cell text, so `cat` it). Its shape:

```python
# ===== t16_newd (12-13): same-formula macrocycle rank-1 swap, after the c2 swap =====
RB_RANKS = (1, 2, 3, 4)     # ranks 2-5
RB_DROP = 5                 # rotatable bonds fewer than the leader
RB_CAP = 15                 # lists probed at most

def _rb_run(work='/kaggle/working', g=None):
    # IS_RERUN only; needs _C2_E160_STATE applied; needs c2{C2_ARM}_real_audit.json ('fired' = lists c2 moved);
    # skips C2_LIB_GUARD lists; for each list: same formula as L[0], >=RB_DROP fewer rot bonds,
    # CP (=_C2_NEURAL index 2) must rank the candidate #1 over every other list member
    ...
    sub.to_csv(.../'submission_pre_rb.csv'); os.replace(tmp, 'submission.csv')

if __name__ != 'c2_test':
    try: _rb_run()
    except Exception: ...  # submission.csv left as c2 wrote it
```

The full text to paste is `analysis/deepseek/work/t16_newd_rb_cell.py` (read the file; it is exactly what was
exec'd for every number below). Three deliberate properties: it **skips any list c2 moved** (from this run's
`c2a_real_audit.json`, with `submission_pre_c2probe.csv` as a second guard) so no existing fire can be
displaced; it writes nothing unless it fires; and any error leaves `submission.csv` as c2 wrote it.

**Price** (r5 clean 116, shipped text exec'd, wcap's delivered lists as the base):

| order | fires | fires on truth-at-1 lists | fix/hurt/neutral | units | md5 half0/half1 | jitter mean/p95 | p_ge |
|---|---:|---:|---|---:|---|---|---:|
| nnpop (ship-like) | 4 | **0 / 31** | **3/0**/1 | **+1.7500** | +1.00 / +0.75 | −0.49 / +0.25 | **0.0005** |
| san | 5 | **0 / 5** | **4/0**/1 | **+2.8500** | +1.30 / +1.55 | −0.01 / +0.75 | **0.0005** |

Fires, nnpop: `JKBXTXMXBDJJQA` truth 2→1 (Δrot −12, CP +2.00σ), `MOBWRRIAIHYXLB` 2→1 (−6, CP +1.55σ),
`OHHAWMYRUPJTKQ` 4→1 (−8, CP +0.93σ) = +1.75; `GNRHIDBFAWGJDI` 5 (Δrot −6, CP #1) is neutral — its truth is
at rank 15, so the swap is score-free there (the family's one false positive on this bench, cost 0.0000).
san adds `OYHPNVXZUBWKJE` 5→1 (+0.80) and `MLBROOJXUZKDHY` 5→1 (+0.80).

Robustness (`work/t16_newd_sweep.py`, completed run, same shipped text). nnpop: `RB_DROP` 3, 4, 5 and 6
give **identical** fires and +1.7500 (the 3 fixes are at −12, −6, −8); 8 gives 2 fires / +1.2500 / p_ge
0.0025; 10 gives 1 fire / +0.5000. `RB_CAP` 6, 8, 15: identical. `RB_RANKS` 2-4: 3 fires / +1.7500; ranks
2-3 only: 2 fires / +1.0000. san is flatter still: drop 3/4/5/6/8 all give 5 fires / +2.8500 (drop 3 adds
one non-band fire at 0.0000), drop 10 gives 2 / +1.3000, ranks 2-4 gives 3 / +1.2500, ranks 2-3 gives 1 /
+0.5000. No threshold choice is load-bearing.

**Risk.**
1. **n = 4.** Four fires on 113 eligible lists; three of them are peptide/lactone macrocycles of the same
   shape. At 400 molecules the hidden reach is ~14 fires, so the honest expectation is ~10 fixes and ~4
   demotions — positive but with a wide band, and the measured p_ge is the minimum the 2,000 draws can give.
2. **The guard is the whole safety case, and it is one channel.** Without it (`nocp_drop5`: same formula +
   Δrot only) the family is 12 fires, 2 fixes, **6 hurts, three of them on lists wcap gets right**, −0.92
   units. The CP-#1 condition is what turns a loser into +1.75, so the rule depends on CP's within-list
   ranking being right on the 25-list; on r5 it is, on the board it is untested for lists this shape.
3. **Mass bookkeeping.** The swap never changes a mass term (identical formula), but 2 of the 4 fires
   (`JKBXTXMXBDJJQA`, `OHHAWMYRUPJTKQ`) sit on lists whose shared formula is ~1 Da off the precursor under
   the annotated adduct (the cached mass column duplicates `prec` there). If the board's list builder
   mass-gates those lists away, this rule simply has no target — a tie, not a loss — but it also means the
   r5-clean evidence may not transfer 1:1.
4. **No interaction with what is queued.** The rule re-proposes none of wc50/wcu/wcn/px/wcg/wsk/wr3*/hlib/hnf;
   it is orthogonal to the arm-a/arm-b vote logic and to the inverse-guard kernels, and it is capped at 15.

---

## 4. Idea 2 — cell 41, same block: "CP #1 **or** 2 of 4 models rank it #1"

Same rule, same cell, same site; one guard line changed. On this bench it is strictly better and still
fires on zero correct lists, but it leans on one list (`CHDGJSXGBVKFIF`), so it is an add-on, not a
replacement.

**Exact old text** (inside the Idea-1 block):

```python
            # CP is _C2_NEURAL index 2; CP must rank c above every other list member
            clim = sc[2]
            if not all(clim > _c2_f(N4[2].get(s)) for s in L if s != c):
                continue
```

**New text:**

```python
            # CP is _C2_NEURAL index 2; accept CP's #1, or a 2-of-4 model #1
            clim = sc[2]
            cp1 = all(clim > _c2_f(N4[2].get(s)) for s in L if s != c)
            n1x = sum(1 for i, dd in enumerate(N4) if all(sc[i] > _c2_f(dd.get(s)) for s in L if s != c))
            if not (cp1 or n1x >= 2):
                continue
```

**Price** (`work/t16_newd_i2.py`, rest identical):

| order | fires | fires on truth-at-1 lists | fix/hurt/neutral | units | md5 halves | jitter mean/p95 | p_ge |
|---|---:|---:|---|---:|---|---|---:|
| nnpop | 5 | **0 / 31** | **4/0**/1 | **+2.2500** | +1.00 / +1.25 | −0.62 / +0.09 | **0.0005** |
| san | 6 | **0 / 5** | **5/0**/1 | **+3.3500** | +1.30 / +2.05 | −0.02 / +0.75 | **0.0005** |

It adds exactly `CHDGJSXGBVKFIF` (truth 2→1, Δrot −7, V9 and V11 rank it #1 but CP puts it 3rd) on both
orders, +0.50 each.

**Risk.** n = 1. The added condition is the same shape as the arm-b "2 of 4 agree" test, but here the two
agreeing models are *not* CP — the one channel that carries the family — and `CHDGJSXGBVKFIF` is a
tautomer-heavy peptide where V9/V11 could be reading the ring as an open chain. The measured cost is 0 and
the ceiling is +0.50 per order, so it is cheap; still, if only one of the two ideas is taken, take Idea 1.

Rejected in the same completed sweep. **The unguarded family** (`nocp_drop5`, same formula + Δrot only):
nnpop 12 fires, 2 fixes, **6 hurts — 3 of them on lists wcap gets right — −0.9200** (p_ge 0.2259), while the
same text on san is 13 fires / 5 fixes / 0 hurts / +3.3500. The guard therefore costs nothing on san and
everything on the ship-like order, which is why it stays. `any1_drop5` (one model's #1, no CP) is the same
12 fires on nnpop: every correct-list fire there has exactly one model at #1, so the **2-of-4** step in
Idea 2 is what separates `CHDGJSXGBVKFIF` from those 3. `cp_plus1` (CP #1 **and** 2 models above): nnpop
2 / +1.2500, san 4 / +2.3500 — it throws away `MOBWRRIAIHYXLB` (nnpop) and `MLBROOJXUZKDHY` (san) for
nothing.

---

## 5. Where the numbers live

| file | what |
|---|---|
| `work/t16_newd_c41_wcap.txt` | wcap cell 41 verbatim, line numbers for the old text |
| `work/t16_newd_rb_cell.py` | **the new cell text** (120 lines, appended verbatim; this is what was exec'd) |
| `work/t16_newd_compile.py` | `cell41` + appendix compiles; the appended text leaves the cell body byte-identical |
| `work/t16_newd_parity.py` / `.txt` / `t16_newd_parity.json` | Idea 1 on both orders, shipped text, 2,000 draws |
| `work/t16_newd_i2.py` / `.txt` / `t16_newd_i2.json` | Idea 2 (relaxed guard) on both orders |
| `work/t16_newd_sweep.py` / `.txt` / `t16_newd_sweep.json` | threshold/cap/guard sweep incl. `nocp`/`any1`/`cp_plus1` |
| `work/t16_newd_cand.csv` | every rank 2-5 candidate on all 116 lists with the features a one-liner can see |
| `work/t16_newd_anat.py/json`, `t16_newd_leader.py/txt`, `t16_newd_table2.md` | the anatomy behind §1-§2 |
| `work/t16_slots.json`, `t13b_Q_nnpop.pkl`, `t13b_Q_san.pkl`, `t16n_truthppm.pkl` | reused caches |

No file outside `analysis/deepseek/` and `work/t16_*` was written; `kaggle/` and `HANDOFF.md` untouched;
nothing was pushed or submitted.
