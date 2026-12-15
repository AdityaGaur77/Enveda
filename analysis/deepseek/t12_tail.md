NO-GO

# T12_TAIL — reorder only ranks 2-25 of p531r2w (rank 1 locked), priced on r5 clean

## Defaults rejected

1. **"Re-sort the tail with the same 4-V-model z-sum the list was already built from"** — the obvious first
   attempt (keep the proven signal, just let cell 41 recompute it). Rejected, and measured, because it is the
   one arm that separates *signal* from *normalisation*: the list order was built from pool-level z over
   300/1000 candidates, while cell 41 can only re-derive z over the 25-row window (`_c2_z`). Re-sorting by the
   *identical* four-scorer signal at window scale costs **-1.35 units (-0.012 MRR)**; at pool scale the same
   sort is exactly the identity (0 rows moved, verified). It is a bug, not a lever. (Fits here because the
   swap cell is the only place a tail change can live, and it does not see the pool.)
2. **A popularity / re-tuned-`lam` prior** ("promote the most popular tail candidate"). Rejected: closed twice
   — popularity/LOTUS priors hurt in October (research/r1211/R4_FOR_MAIN.md), and co3/fl2's weak-group tail
   fill at ranks 2-25 lost -0.007 on the board — and on this bench it is *again* the best arm of the
   whole family (+0.50 promote-to-2, +0.27 for the 6-25 sort, both halves +, p=0.001 against every control).
   That is the bench reproducing the closed prior — plus 0.1 SE, i.e. 20x below the "means anything" bar.
3. **ICE/GL in the tail.** Rejected: the deployed order already weights ICE .25 / GL .25 (.34/.26 on one-sim
   lists), so a tail re-sort by a subset of the fusion re-derives it — BR_SIG measured exactly this (+0.00 on
   the board-comparable six context, 0 r8 reach). And the only bucket with headroom here (ranks 6-25, 13
   lists) is **13/13 positive-mode `[M+H]+`** — the best-covered bucket, where the deployed fusion already has
   its full ICE/GL weight.
4. **Subformula coverage** — not touched: it is T12_SUBF's arm, and BR_SIG/BR_WILD already closed the cheap
   fragment-coverage variants (anti-predictive margin, -3.0 units).
5. **A learned tail reranker** — closed ("lift = popularity"), needs training + inference, not a cell change.

Job: find a *different signal* (neural agreement, ICE/GL, subformula coverage, popularity) that improves the
MRR of the 2-25 tail while rank 1 stays fixed, and price it on the leak-free r5 bench. **Verdict: no tail
reorder qualifies.** Two least-bad, fully specified arms are priced below (both negative, neither shipped):
a 6-25 consensus sort (**-0.31 units, 1 truth up / 12 down**) and an all-four consensus promotion to rank 2
(**-0.04 units, 0 rescues / 2 breaks**).

The one number worth carrying to the final picks: **on the 13 lists that hold the entire tail prize, the
truth is the four-model consensus-best tail candidate on 0 of 13 lists, and the best-single-model candidate
on 0 of 13.** The only signal that ever puts a deep truth at the tail top is popularity (4/13) — closed
twice, and the reason this bench keeps re-finding it.

The SKILL_RULE jitter control is run on the same region: fit-selected sigma 0.1 gives **+0.015 test units**
(+0.0001 MRR), so the convexity trap is ~0 here and nothing below is a jitter artifact.

## The prize, sized before any rule

Bench = the N1 leak-free convention, 116 r5 clean lists (`r5_clean150.parquet` ∩ `research/r1213/ft/hold_keys.txt`),
base order = the `a_lists` proxy for p531r2w's list (4-V-model z-sum .48/.22/.16/.14 + .25·z(pop), top 25).

| quantity | value |
|---|---|
| base MRR@25 | **0.3266** (per-list sd 0.4288, SE **0.0398**; fit 0.2786 / test 0.3713) |
| truth at rank 1 / 2-5 / 6-25 / absent | 31 / 14 / **13** / 58 lists |
| ceiling: every 2-25 truth moved to rank 2 | +6.62 units = +0.0570 MRR |
| ceiling: the 6-25 bucket only | +5.15 units = +0.0444 MRR |
| ceiling: deep truth moved to rank **6** only | +0.82 units = +0.0071 MRR |
| lists with duplicate metric keys in the 25 | 0 (the "stable-dedupe the tail" reorder has zero reach) |

So the reachable prize is 13 lists. The one board-calibrated pair we have is r2w: **+2.0 bench units = +0.004
board** (research/r1211/MAIN_RESEARCH_1211.md line 38). At that rate a tail rule needs about **+1.2 units here**
to be worth a slot — i.e. ~2.4 full rescues out of 13. Every arm below is far from
that, and the 58 absent + 31 rank-1 lists are untouched by construction (rank 1 locked; reorders never change
whether the truth is in the 25), so the denominator can never improve.

## What was priced

All 116 lists, md5 50/50 halves, identity check first, and rule-matched controls:
**signal-value shuffle** within the window (1,000 draws), **placement jitter** (same move form, random
challenger), **random tail permutation** (1,000 draws), plus the SKILL_RULE **random score jitter**
(5 sigmas, 100 draws each, fit-selected). Units = summed MRR@25 change over 116 lists.

| arm | lists hit | units | fit / test | up / down | control p95 | verdict |
|---|---:|---:|---|---:|---:|---|
| identity (sort by the score that built the order) | 0 | 0.000 | 0 / 0 | 0 / 0 | — | sanity ✓ |
| full tail, window-z **min** (consensus) | 111 | **-1.343** | -0.808 / -0.534 | 6 / 15 | -1.912 | dead |
| full tail, window-z mean | 111 | -1.392 | -0.616 / -0.776 | 4 / 16 | -1.868 | dead |
| full tail, window-z max (best model) | 111 | -1.272 | -0.123 / -1.149 | 5 / 14 | -1.868 | dead |
| full tail, **pool-z** min / mean / max | 111 | -1.136 / -1.203 / -1.291 | both halves - | 4-9 / 11-16 | ≤ -1.84 | dead |
| full tail, popularity | 111 | +0.165 | -0.026 / +0.191 | 11 / 12 | -1.747 | closed prior |
| one-pass bubble (all 4 agree up one rank) | 142 swaps / 75 lists | -0.068 | -0.018 / -0.050 | 1 / 2 | **+0.167** | below chance |
| bubble at 0.25 / 0.5 z-margin | 50 / 18 swaps | -0.083 / 0.000 | - | - | +0.167 / 0.000 | dead |
| promote argmax(consensus) to rank 2 | 70 | -0.873 | -0.419 / -0.454 | 1 / 12 | -0.359 | dead |
| promote argmax(pool-consensus) to rank 2 | 77 | -0.468 | -0.013 / -0.454 | 2 / 11 | -0.191 | dead |
| **all four above rank 2** (parameter-free) | 12 | **-0.038** | 0.000 / -0.038 | 0 / 2 | +0.353 | Idea 2 |
| 6-25 sort by window-z min | 111 (108 changed) | **-0.307** | -0.201 / -0.105 | 1 / 12 | -0.120 (38% of random sorts beat it) | Idea 1 |
| 6-25 sort by pool-z min | 111 | -0.227 | -0.142 / -0.085 | 3 / 10 | -0.120 | Idea 1 variant |
| 6-25 promote by consensus | 85-102 | -0.085 .. -0.138 | both halves - | 0 / 5-11 | +0.040 | dead |
| 6-25 sort / promote by popularity | 111 / 96 | +0.273 / +0.238 | both halves + | 7/5, 5/4 | -0.138 / +0.044 | closed prior |

Three measurements carry the verdict:

1. **A full tail re-sort is destructive even with the right signal.** The incumbent tail is a pool-level
   fusion; re-deriving it from 25 rows loses 1.1-1.6 units whatever aggregation is used, at every popularity
   weight tested (lam 0: -0.68, lam .25: -1.34, lam .40: -1.63 for the consensus sort).
2. **Restriction to the target bucket does not rescue consensus.** Sorting only ranks 6-25 by consensus moves
   **1 truth up and 12 down**; the observed -0.31 is *worse* than 38% of random re-sorts of the same region.
   On the 13 deep lists the truth's rank under min-z is 6,5,19,25,24,5,12,5,16,12,5,19,25 (mean 13.7) against
   a base mean of ~11 — no net movement, and it is **never** the argmax (0/13).
3. **A "neural agreement" tail rule is a popularity rule in disguise.** Inside a positively-weighted fusion of
   the same four models, "all four score a tail candidate above rank 2" is structurally impossible; it fires
   only when the .25 popularity term overrode the agreement. Measured fire counts of the parameter-free
   all-four rule: **0 at lam 0, 12 at lam .25, 28 at lam .40** — i.e. the reach of the rule is created by the
   pop weight, and its two "breaks" are the two lists whose truth sits at rank 2.

### The trap that would have made this look like a win

Priced on the *sanpier* base (n1_leakfree's primary independent order), the identical consensus tail sort
earns **+4.50 units (+0.039 MRR), both halves positive (+2.58 / +1.93), 20 truths up / 3 down, control p95
-0.14** — it would have read as the best arm of the round. On the deployment-faithful neural+pop base the same
code earns **-1.34**. The san base has top-1 2/30 truth-in lists (a weak-leader context); the "gain" is the
neural-vs-sanpier gap, not a tail signal. n1_leakfree's san order is safe for *targeted* rank-1 votes and
unsafe for anything that re-sorts a list. Any future tail idea must be priced on the neural+pop base.

### Incremental price after the swap cell

Re-priced on the post-r2w state (r2b fires 0 and r2w 3 fires on this base — the board's 7 real fires,
research/r1211/MAIN_RESEARCH_1211.md line 38, come from post-VT/STRAT leaders this proxy cannot
reproduce). Because the swap only exchanges ranks 1 and 2, ranks 6-25 are byte-identical, so Idea 1's price
is unchanged; Idea 2 sees the old leader at rank 2 and fires 8-14 times: **-0.038 units, 0 up / 2 down**.

## Idea 1 (least-bad, **do not ship**) — 6-25 consensus sort

**Exact change on kaggle/p531r2w, cell 41 only.** Add to cell 41 (next to `_c2_z`) and apply it to every row,
fired or not, in `_c2_run`'s final `out` build:

```python
def _c2_tail(L, S):
    """ranks 1-5 untouched; ranks 6..25 re-sorted by min_k z_k (window z). Any doubt -> unchanged."""
    try:
        if len(L) < 7:
            return L
        Z = [_c2_z(L, S.get(n) or {}) for n in _C2_NEURAL]
        def sc(s):
            v = [z.get(s, _c2m.nan) for z in Z]
            return -9e9 if not all(_c2m.isfinite(x) for x in v) else min(v)
        return L[:5] + sorted(L[5:], key=lambda s: -sc(s))   # stable: ties keep the incumbent order
    except Exception:
        return L

def _c2_tailrow(x, S):
    L = [t for t in x.split(';') if t]
    return ';'.join(_c2_tail(L, S))          # permutation: same multiset, same length
```
and `out = [_c2_tailrow(_c2_swap(m, x), S) for m, x in zip(ids, sub.smiles)]`. Nothing else changes; the
multiset assertion in cell 41 and cell 42's `<= 25` assertion still hold.

**Price:** -0.307 units = **-0.0027 MRR** (fit -0.201 / test -0.105), 1 truth up / 12 down on the 108
reordered lists; pool-z variant -0.227 (p 0.17). Both halves negative, and a random re-sort of the same
region beats it 38% of the time. The snippet above was executed against the bench (`t12t_verify.py`) and
reproduces the priced -0.306527 / 108 lists exactly.
**Risk:** negative on every measurement; magnitude ~-0.003 MRR on the bench, board direction negative (unknown
size), nothing else. No identified upside.

## Idea 2 (least-bad, **do not ship**) — all-four promotion to rank 2

**Exact change on kaggle/p531r2w, cell 41 only.** Same placement; parameter-free (no delta, no cap needed —
the gate supplies its own selectivity):

```python
def _c2_tail2(L, S):
    """move a rank>=3 candidate to rank 2 only if all four scorers rank it above the rank-2 candidate."""
    try:
        if len(L) < 4:
            return L
        Z = [_c2_z(L, S.get(n) or {}) for n in _C2_NEURAL]
        if not all(_c2m.isfinite(z.get(L[1], _c2m.nan)) for z in Z):
            return L
        hits = [j for j in range(2, len(L))
                if all(_c2m.isfinite(z.get(L[j], _c2m.nan)) and z[L[j]] > z[L[1]] for z in Z)]
        if not hits:
            return L
        j = max(hits, key=lambda k: min(z[L[k]] - z[L[1]] for z in Z))
        return [L[0], L[j], L[1]] + [s for k, s in enumerate(L[2:], 2) if k != j]
    except Exception:
        return L

def _c2_tail2row(x, S):
    L = [t for t in x.split(';') if t]
    return ';'.join(_c2_tail2(L, S))
```
and the same `out = [_c2_tail2row(_c2_swap(m, x), S) for m, x in zip(ids, sub.smiles)]` placement as Idea 1.

**Price:** -0.038 units = -0.0003 MRR (fit 0.000 / test -0.038), 8-14 fires, **0 rescues / 2 breaks**
(the two lists whose truth is at rank 2 lose one rank each); placement-jitter p95 +0.353, p = 1.0.
**Risk:** ~0 either way, and no upside. Mechanically it is the closed popularity prior: the rule cannot fire
at all on a pure neural order (0 fires at lam 0), 12 at lam .25, 28 at lam .40. The snippet reproduces the
priced -0.037698 / 12 lists exactly in `t12t_verify.py`.

## What would change the verdict

- A tail signal that puts the deep truth at the **top of the tail on >2 of 13 lists**. Nothing cheap does:
  4-model consensus 0/13, best single model 0/13, mean-z 0/13, ICE/GL unusable on the weak bucket, subformula
  is T12_SUBF's arm. Popularity does 4/13 — and it is the closed prior, at 0.1 SE.
- Better power, not a better signal: the hidden deep bucket is 31% of misses (Helper A) against 13/85 = 15%
  here, so a future bench with ~2x the tail lists would double the units without changing any verdict above.
- For the final picks: this is the bracket for **r2c** (the only live "re-sort 2-25" probe, priced +0.001 from
  its own 12-arch fusion). Two independent aggregations here land at -0.003 and 0.000, so r2c's +0.001 is most
  likely its own proxy artifact. Do not spend the second slot on it.

## Artifacts (all under analysis/deepseek/)

`t12t_bench.py` (r5-clean loader: window z via cell 41's own `_c2_z`, plus pool z, pop, san; identity check),
`t12t_exp1.py` (full-tail aggregations), `t12t_exp2.py` (identity / pool-vs-window / bubble / promotions),
`t12t_exp3.py` (6-25 region sorts, region controls), `t12t_exp4.py` (lam sweep + san-base trap),
`t12t_exp5.py` (incremental price after the r2w swap), `t12t_numbers.py` (power, ceilings, duplicate keys),
`t12t_jitter.py` (SKILL_RULE random-score-jitter control), `t12t_verify.py` (the two cell-41 snippets
re-run on the bench), `t12t_deep.py` (deep-bucket signal power),
`t12t_six.py` (ICE/GL window reach); JSON in `work/t12t_exp{1..5}.json`, `work/t12t_numbers.json`,
`work/t12t_jitter.json`, `work/t12t_deep.json`, `work/t12t_six.pkl`.
Nothing was built, pushed, or written outside analysis/deepseek/.
