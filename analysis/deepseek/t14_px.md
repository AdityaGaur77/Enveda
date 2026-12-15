NO-GO — the wider rule is dead on every bench that can price it (−0.22 MRR on v69, **0 fixes by construction**), and `px`'s reach is **0** on all three populations where it can be measured honestly. The already-built `kaggle/p531px` probe is unchanged by this report; nothing here justifies a slot ahead of the queue.

# T14_PX — px reach is 0/152 off-train-truth lists, and "any train molecule at rank 1" is a −0.22 MRR self-demotion

Task: count `px`-eligible lists (rank-1 candidate is an `enveda-np-examples` key, list has ≥2 members,
list not library-matched) on the REAL `data/test.parquet` candidates if a saved hidden-like list output
exists, otherwise on the leaky benches; and price the wider rule (demote **any** `train.parquet`
molecule at rank 1 with no strong library match), reporting fires and fix/hurt where truth is known.

Base `kaggle/p531wcap` = 0.543. Prices are r5 clean only (116 lists = `research/r1213/ft/hold_keys.txt`
∩ `work/r5_clean150.parquet`, md5 50/50 halves, 2000-draw same-size jitter control, `n1_leakfree.py`
framework). Every v69 / np209 / coco36 / panel number below is **leaky** — those benches are built out
of the published example catalogue, which is exactly the population the rule targets.

| population | lists | `px` fires | guard-pass | rank-1 example *is* the truth | ΔMRR (guard-pass where known) |
|---|---|---|---|---|---|
| r5 clean (truths off-train) | 116 | **0** | – | – | **0.000** |
| coco36 (truths off-train) | 36 | **0** | – | – | **0.000** |
| real test, saved run (12 visible) | 12 | **0** | 0 (12/12 lib = 1.0) | – | – |
| v69 (truths in EX 193/195) | 195 | 77 | 54 | **76 / 77** | **−27.0 = −0.138 / list** |
| np209 (truths in EX 209/209) | 209 | 15 | unknown | 14 / 15 | −7.0 = −0.033 / list |
| panel ∩ np-lists (truths in EX 562/750) | 195 | 12 | unknown | 11 / 12 | −5.0 = −0.026 / list |

---

## Defaults rejected

The four moves anyone tries first, and the number that kills each:

1. **"Read `px` reach off the saved real-test run"** (`p524_kaggle_out`). It is not a run of the 0.543
   stack: `frozen_run_info.json` / `execution_receipt.json` say `is_full_run: false`,
   `processed_molecules: 12`, `output_molecules: 400`. The 388 unprocessed rows are **`CCO`
   placeholders** (`metric_key = LFQSCWFLJHTTHZ`, ethanol) with `library_max = 0.0`; only 12 rows carry
   25 real candidates. A 400-molecule reach count is not derivable from it (see §1).
2. **"Generalise `px` to any train-set molecule at rank 1"** — the task's wider rule. It is the one
   edit that makes the failure mode structural: on v69/panel/np209 the bench truth **is** in
   `train.parquet` (193/195, 209/209, 562/750), so the challenger ("first non-train candidate") can
   never be the truth and the fix count is **0 by construction** while up to 104 lists lose MRR.
   Price: −0.217 MRR on v69. §5.
3. **"Tighten the library guard until it protects an example leader when it is right"**
   (`C2_LIB_GUARD` 0.825 → 0.85…0.95). Measured and backwards: the harm fires span `library_max`
   **0.003–0.946** (median 0.594) and the AUC of `lib` for predicting "the rank-1 example is the
   truth" is **0.263** — the *wrong* sign, because the correct example leaders are precisely the ones
   with no library spectrum of their own. Every higher τ makes the price worse (−27.0 → −38.0 units on
   v69). §4.
4. **"Count the v69 / np209 / panel fires as `px` reach"**. They are the opposite population: 193/195,
   209/209 and 562/750 of those bench truths are themselves `enveda-np-examples`, and 76/77 of the
   v69 fires are the *correct* leader. The benches can only show `px`'s harm case; neither can show
   the hidden case (truth not in the example set), and the two benches that are hidden-like fire 0
   times. §3.

What I did instead: read the real-test artifacts to their atomic level (§1), then ran the exact
`px` pick (`first non-example candidate → rank 1`, leader → rank 2) and the exact wider pick on every
population with truth attached, with the push-down of ranks 2..j computed analytically and checked
against `n1_leakfree.move_rank_list`.

---

## 1. The only saved real-test output is a 12-of-400 diagnostic run

`analysis/deepseek/p524_kaggle_out` is a partial rerun (a candidate-promotion fix, 12 molecules), not
the shipped stack's list output:

| artifact | what it holds |
|---|---|
| `submission.csv` | 400 rows, **13 unique SMILES**: 388 × `CCO`, 12 × 25-candidate lists |
| `baseline_submission.csv` | same split (388 × `CCO`, 12 × 25) |
| `frozen_candidate_evidence.parquet` | 688 rows = 388 × 1 + 12 × 25; `library_max` = 0.0 on the placeholders, **1.0 on all 12 processed molecules** |
| `eng_lists.json` / `vt_lists.json` | 12 molecules only |
| `candidate_audit.csv` | 12 rows |

The 12 processed molecules are the **visible** ones (their own structure is in the shipped library, so
`library_max = 1.0`) — exactly why cell 41 opens the guard on commit (`guard = C2_LIB_GUARD if rerun
else None`, line 244: "the visible molecules are library-matched"). Consequence:
the real-test reach of `px` is **not measurable**; the 12 available lists are the least likely in the
400 to have an example at rank 1, and all 12 are guard-blocked anyway. On those 12: `px` fires **0**,
and no list contains an example anywhere in its 25 (0/12).

Hidden-set extrapolation, from the two honest benches: 1 of 116 r5 lists contains an example anywhere
in the top 25 (rank 18, truth absent); `px` needs it at **rank 1**. If the 388 hidden lists behave like
r5, expected fires ≈ 0–3 of 388 and the `PX_CAP = 15` never binds.

## 2. px on r5 clean — 0 fires, 0.000 units, and the oracle is 0.000 too

`px` uses `library_max < 0.825`; on r5 I price with the notebook's own modified-cosine statistic
(`t13_libnear u_cos`, 116/116 computed, 10/116 lists ≥ 0.825). Rank-1 is an example on **0/116** lists,
so:

| arm | fires | fix | hurt | units | half0 / half1 | jitter p95 | p_ge |
|---|---|---|---|---|---|---|---|
| px (guard 0.825) | 0 | 0 | 0 | **0.000** | 0.0 / 0.0 | n/a | n/a (0 fires) |

No control can be beaten when the arm cannot fire. The single r5 list that carries an example puts it
at **rank 18** with the truth absent, so even an oracle that teleported it to rank 1 would score 0.000:
the reachable ceiling on hidden-like data is zero, not "small".

## 3. Why the leaky fires are not reach

`enveda-np-examples` = 250 IK14 (266 with tautomer keys). Overlap of each bench's **truth keys** with
that set, and `px`'s fires:

| bench | truths in EX | lists | px fires | guard-pass | fires where the example is the truth |
|---|---|---|---|---|---|
| v69 (195) | 193/195 | 195 | 77 (39%) | 54 | **76** |
| np209 | 209/209 | 209 | 15 (7%) | unknown | **14** |
| panel (np-lists ∩ anat2) | 562/750 | 195 | 12 (6%) | unknown | **11** |
| coco36 | **0/36** | 36 | **0** | – | – |
| r5 clean | **0/116** | 116 | **0** | – | – |

Every bench where `px` has reach is a bench whose truths are published examples, so the rule is being
asked to demote correct answers; the two benches whose truths are off-train have no rank-1 example to
act on. v69 price: **−38.0 units / 195 lists = −0.195 MRR** (−27.0 = −0.138 on the 54 guard-pass lists).
np209: −7.0 units (unguarded upper bound; the guard is unknown there, and on v69 the same population
gates 70% of fires, so expect ≈30% to survive). No arm has a positive net.

## 4. The library guard cannot separate right from wrong

On the 77 v69 fires, `library_max` of the list versus "the rank-1 example is the bench truth":

| group | n | lib median | lib min | lib max |
|---|---|---|---|---|
| leader is the truth | 76 | 0.594 | **0.003** | **0.946** |
| leader is wrong | 1 | 0.836 | 0.836 | 0.836 |

AUC(`lib` → leader is truth) = **0.263**. Raising τ only adds harm back:

| τ | fires | units | fix | hurt |
|---|---|---|---|---|
| 0.825 | 54 | −27.0 | 0 | 54 |
| 0.850 | 60 | −29.5 | 0 | 60 |
| 0.900 | 70 | −34.5 | 0 | 70 |
| 0.950 | 77 | −38.0 | 0 | 77 |

Mechanically this is why: whether an example has a strong library match is decided by whether *a
measured spectrum of it* is in the shipped library, not by whether it is the answer; on this bench it
usually is not, so right and wrong examples land on the same side. The guard is a membership test, not
a confidence score (same finding as `t13_libnear.md` §1).

## 5. The wider rule ("demote any train-set molecule at rank 1")

Exact pick: leader key ∈ `train.parquet` IK14, `library_max < 0.825`, ≥2 members, challenger = first
candidate whose key is not in train; leader → rank 2.

| population | fires | guard-pass | fix | hurt | units | per list |
|---|---|---|---|---|---|---|
| r5 clean | 5 | 5 | **0** | **0** | **0.000** | 0.000 |
| v69 (leaky) | 125 | 82 | **0** | 104 (70 gated) | −42.4 (−29.7 gated) | **−0.217** |
| np209 (leaky, guard unknown) | 28 | – | **0** | 15 | −7.5 | −0.036 |
| panel (leaky, guard unknown) | 23 | – | 1 | 22 | −10.2 | −0.052 |
| coco36 (leaky, truths off-train) | 3 | – | 1 | 0 | **+0.5** | +0.014 |

r5 detail: 5 fires on `MIOIQVMYKDEKTF` (lib 0.431), `USEBIPUIVPERGC` (0.395), `UXJNZRSUVQOULI`
(0.454), `WOBHKFSMXKNTIM` (0.074), `ZKMZBAABQFUXFE` (0.785); truth ranks 0, 0, 0, 16, 0. All five are
neutral (the rank-16 truth is deeper than the challenger, so nothing moves), units **0.000**, halves
0.0 / 0.0. 2000-draw same-size jitter control on the same guard-open region: mean **−0.526**, p95
**+0.50**, p_ge **0.330** — the arm does not beat its own null, because the null's random moves hit
rank-1 truths while these five fires do not.

The fix count is **0 on every bench whose truths are in train**, and that is not a coincidence: the
challenger is required to be non-train, so if the truth is in train it can never be the challenger,
while the leader can be the truth (76/76 of v69's rank-1-truth lists are demoted). The rule is a bet
that the hidden truth is *outside* `train.parquet`. On the one bench where that holds and the rule has
reach (coco36, 36 lists), it fires 3 times and gains +0.5 units — 1 fix, 0 hurts, +0.014 MRR. That is
the entire positive evidence, on 3 lists, from a leaky bench.

---

## Idea 1 (rejected) — `px` exactly as already built (`kaggle/p531px`)

**Cell index:** 41 of `kaggle/p531wcap`. **Old text** (the cell's last block, byte-exact):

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

**New text:** that block replaced by `work/c13_pex_cell.py` verbatim (60 lines: `PX_CAP = 15`,
`_px_pick`, `_px_run`) followed by its own guard:

```python
if __name__ != 'c2_test':
    try:
        _px_run()
    except Exception:
        _c2tb.print_exc()
        if not IS_RERUN:
            raise
        print('[px] unexpected error: submission.csv left as c2 wrote it', flush=True)
```

The exact resulting cell is `kaggle/p531px/casmi26-p531px.ipynb` cell 41 (21,444 chars); nothing in
this report changes a byte of it.

**Price:** r5 clean **0 fires, 0.000 units** (oracle 0.000 — the only r5 example sits at rank 18 on a
truth-absent list). Real test: 0/12 visible lists fire (all guard-blocked at `library_max = 1.0`), and
hidden reach is unmeasurable; r5-like extrapolation says ≈0–3 of 388.
**Risk:** on any population whose rank-1 examples include the answer (v69-like), each fire is −0.5 RR.
The guard cuts most of that harm (54 of 76 fires on v69) but everything that survives is still harm:
23 guard-pass fires, 22 of them correct leaders, −0.138 MRR. `px` is a 0-to-3-fire coin flip whose
entire upside, if every fire is a fix, is +1.5 units = **+0.0038 MRR** — the same order as the public
probe's +0.0033 CI [0, +0.0083]. It is a board lottery, not a priced edge.

## Idea 2 (rejected) — the wider rule, appended after the same cell-41 block

**Cell index:** 41 of `kaggle/p531wcap`, same old text as Idea 1. **New text:** the same block, then:

```python
# ===== t14 wide (12-13): demote ANY train-set molecule at rank 1 when no strong library match =====
# REJECTED: r5 clean 5 fires / 0.000 units (jitter p95 +0.50); 0 fixes by construction on every bench
# whose truth is in train (v69 -0.217 MRR). See analysis/deepseek/t14_px.md.
WX_CAP = 15
WX_GUARD = 0.825


def _wx_pick(L, trs, key):
    """L: final list. -> index of the first non-train candidate if L[0] is a train key, else None."""
    if len(L) < 2 or key(L[0]) not in trs:
        return None
    return next((j for j in range(1, len(L))
                 if L[j] not in _C2_BAD and key(L[j]) is not None and key(L[j]) not in trs), None)


def _wx_run(work='/kaggle/working', g=None):
    g = globals() if g is None else g
    if not g.get('IS_RERUN'):
        return None
    formula, key = _c2_chem()
    tr = _c2pd.read_parquet(_c2o.path.join(str(g['COMP']), 'train.parquet'), columns=['inchikey14'])
    trs = set(tr.inchikey14.astype(str))
    sub_path = _c2o.path.join(work, 'submission.csv')
    sub = _c2pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    pre = _c2_lists(_c2o.path.join(work, 'submission_pre_c2probe.csv'))
    lib = _c2_libmax(work, g)
    fires = []
    for mid, x in zip(sub.molecule_id, sub.smiles):
        mid = str(mid)
        L = [t for t in x.split(';') if t]
        if not L or lib.get(mid, 0.0) >= WX_GUARD or (pre.get(mid) and pre[mid][0] != L[0]):
            continue
        j = _wx_pick(L, trs, key)
        if j is not None:
            fires.append((lib.get(mid, 0.0), mid, L[0], L[j]))
    fires.sort()                                                   # weakest library evidence first
    picks = {m: (lead, c) for _, m, lead, c in fires[:WX_CAP]}
    print(f'[wx] train {len(trs)} | eligible {len(fires)} | firing {len(picks)}', flush=True)
    if not picks:
        return None
    out = []
    for m, x in zip(sub.molecule_id, sub.smiles):
        L = [t for t in x.split(';') if t]
        if str(m) in picks:
            lead, c = picks[str(m)]
            assert L[0] == lead and c in L[1:], (m, lead, c)
            L = [c, lead] + [t for t in L[1:] if t != c]
        out.append(';'.join(L))
    res = sub.assign(smiles=out)
    for a, b in zip(sub.smiles, res.smiles):
        assert _c2c.Counter(a.split(';')) == _c2c.Counter(b.split(';'))
    assert int(sum(a != b for a, b in zip(sub.smiles, res.smiles))) == len(picks)
    tmp = sub_path + '.wx_tmp'
    res.to_csv(tmp, index=False)
    assert _c2pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(res)
    _c2o.replace(tmp, sub_path)
    return picks


if __name__ != 'c2_test':
    try:
        _wx_run()
    except Exception:
        _c2tb.print_exc()
        if not IS_RERUN:
            raise
        print('[wx] unexpected error: submission.csv left as c2 wrote it', flush=True)
```

**Price:** r5 clean 5 fires, **0.000 units**, halves 0.0 / 0.0, jitter mean −0.526 / p95 +0.50 /
p_ge 0.330 — it cannot beat its own control.
**Risk:** it is a bet on "the hidden truth is not in `train.parquet`", and the organizers' train *is*
the NP catalogue: v69 −0.217 MRR, np209 −0.036, panel −0.052, with 0 fixes whenever the truth is in
train. Also heavier than `px`: reading the 2.5M-row `inchikey14` column inside the 8.8 h guard, and it
would fire on ~1/3 of any example-truth window. Rejected outright.

## What would have to be true to go

Any one of these, and none is measurable here:

1. **`px` fires on the hidden 388 at all** — r5 says 1/116 lists carry an example anywhere in the top
   25, at rank 18; the rule needs rank 1. A board run is currently the only way to learn `eligible`.
2. **The hidden rank-1 example is wrong** — on every bench we have, 76/77, 14/15, 11/12 of those
   leaders are the answer. The rule's premise (examples are absent from the hidden truth set) is not
   stated by the hosts.
3. **The wider rule has off-train truths** — true only on coco36 (3 fires, +0.5 units). The hidden set
   would have to exclude the entire 275,810-key train catalogue, which is not what a "holdout of
   natural products" normally means.

## Files

- `work/t14_px_r5_exact.py` → `work/t14_px_r5_exact.json` — exact `px`/wide price on r5 clean, halves,
  jitter.
- `work/t14_px_bench.py` → `work/t14_px_bench.json` — reach + fix/hurt on v69 / np209 / coco36 /
  panels / the 12 real lists; `work/t14_anyex.py` — EX/TR overlap of the benches and the "example
  anywhere in the top 25" counts.
- `work/t14_px_guard.py`, `work/t14_px_v69_fires.csv` — the τ sweep and the `lib`-vs-truth AUC.
- `work/t14_lists_probe.py`, `work/t14_lists2.py`, `work/t14_baseline_probe.py`,
  `work/t14_real_lib.py` — the 12-of-400 / `CCO`-placeholder structure of `p524_kaggle_out`.
- `work/t14_c41_wcap.py`, `work/t14_cellcheck.py` — cell 41 source and the exact old-text check;
  `work/t14_check_after.py` — the analytic push-down vs `n1_leakfree.move_rank_list` (0 mismatches in
  20,000 random lists).

**Caveats.** r5 has no `library_max` stage, so the r5 guard is open (irrelevant: 0 fires). The v69
guard uses the notebook's per-molecule `library_max` from `out_v69-fair*/rank_rows.parquet`; np209,
coco36 and the panels have no `library_max` on disk, so their fire counts are unguarded upper bounds
(v69 gates 70% of the same population, so expect ≈30% to survive). Bench numbers also do not subtract
the lists cell 41's c2 swap already changed (the real cell skips those), so every bench fire count is
an upper bound on board reach.
