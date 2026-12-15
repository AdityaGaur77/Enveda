NO-GO — no cross-formula rank-1 rule built on an MS2 subformula-explanation score is worth a board probe: on the leak-free xf instrument the score identifies the truth formula in 49/108 windows (45%) while the shipped leader already has it in 92/108 (85%), and every arm priced here is negative on both md5 halves, exactly zero (a veto that only repairs a loss), or unpriceable because the shipped rule fires 0/50.

# R15_XF — catch a wrong-formula leader, priced on the leak-free cross-formula bench

Task: `analysis/deepseek/TASK_R15_XF.md`. Base `kaggle/p531r2b` (0.535). Nothing was written outside
`analysis/deepseek/`; no push, no submit, no post.

## Defaults rejected

Written before designing anything (SKILL_RULE.txt).

1. **Most-populated-formula lock (FMAJ).** The obvious "the formula with the most candidates wins" rule is already
   priced and dead: `research/r1212/a_xf_rule.py` → NO-GO, and the window counts it needs are IPW-scaled samples
   (`xf_stats.json`), not counts. Rejected.
2. **"Just add a fragment explainer."** The notebook already runs an untrained MetFrag-lite twice: `parallax_physical`
   (cells 9 + 11, `allow_top=True` — it *does* change rank 1, but only for `mol_formula(s) == anchor` challengers) and
   the public reranker that imports `frag_rescore` (cell 12). And `analysis/formula_eval/RESULTS.md` already priced the
   default move (re-rank a formula-restricted universe with that scorer): 0.324 vs 0.988 MRR on `nospec`, 2.3–3.2×
   random — "do not let an untrained fragmentation score re-order the formula universe". Reusing it as a *formula
   picker* is the default that already lost. Rejected as the main arm; kept only as the thing to beat.
3. **Learning/calibrating a small ranker, or sharpening the ppm penalty.** The learned ranker is NO-GO
   (`B_PARKED.md` §4: without popularity 0.515–0.522 vs fixed 0.557) and the ppm penalty is already known to be
   "safe but small" (5/22 wrong leaders > 9 ppm, `B_PARKED.md` §4). Rejected as a design, priced as a control.
4. **Sweeping the shipped knobs again** (4/4 → 3/4, cap 15 → 40, TAU/LAM). `B_PARKED.md` §1–§2 closed those.

What is actually new here: an **untrained composition-subformula explanation score** — no graph, no training, no
popularity — used only as a *formula discriminator* (`E(f)` = share of the query's peak intensity that is a
subformula ion of formula `f`, H-shift 0..H+3, ±2 ppm, max over the molecule's spectra), and a **formula-locked
re-pick of rank 1** rather than a 1↔2 swap. Neither is in the notebook (its physical check is same-formula-only).

## Instrument and what it can price

`research/r1212/xf_bench.py` reproduced exactly (108 r5 clean non-example queries; sampled union = truth-formula
sample + other-formula sample; per-model z over the union; mix .48/.22/.16/.14; truth row = the candidate whose key
is the query key). `truth` in the union for **50** of 108 queries (the number the 300-row sample supports), so every
price below is on those 50 lists, and I report raw units on 50 lists plus a board-equivalent
(`units × 195/50 × 0.00133 = units × 0.0052`) that assumes the same per-list rate on a 195-list bench.

Baseline of the proxy: MRR@25 **0.5193** (vs `xf_bench`'s IPW `mrr_open` 0.4592 — the proxy is easier because it
ranks only the sampled union), formula correct at rank 1 in **92/108**, wrong in **16/108** = 0.148, exactly the
bench's `formula_wrong_share`. Cross-formula rank-1/rank-2 pairs: 28/108.

Two instrument limits that decide the verdict, stated up front:

* **The shipped arm cannot fire here.** Arm b's exact condition (all four neural z above the leader, `fused > 0`,
  z over the 25-list) fires **0/50** on this proxy, while the same 4/4 family fires 11/195 with 7 rescues/1 break on
  the v69 bench that predicted r2b's +0.004. The proxy's rank 2 is a sampled-union rank 2, not a post-STRAT list's
  rank 2. So this instrument cannot price a *gate* on the shipped rule; it can only price the rule family from
  scratch.
* **The proxy is tie-free**, so its jitter control *loses* (−0.457 units/50 at the fit-selected λ=0.2) instead of
  gaining the +0.003 of SKILL_RULE's tie-convexity argument. The jitter bar is therefore conservative here, and the
  arms still fail it.

## Result 1 — the explanation score is a weak formula identifier

`E(f)` over all window formulas, 108 queries:

| statistic | value |
|---|---|
| truth formula is the strict argmax of `E` | **49/108 (45%)** |
| the neural leader already has the truth formula | **92/108 (85%)** |
| on the 92 correct-leader lists: some other formula out-explains the leader | **34/92 (37%)** |
| precision of "another formula explains better" ⇒ "the leader is wrong" | 15 of 49 fires = **31%** (base rate 15%), i.e. the arm would fire on 45% of all windows |
| leader's `E` ties the window max | 44/108 |
| window formulas that explain 100% of intensity | 11% (score saturates) |
| correct leaders whose own formula explains < 10% of their spectrum | **10/92** |

So the score is *worse* than the incumbent as a formula picker (45% vs 85%) and its "an alternative explains better"
alarm is 31% precise against a 15% base rate, firing on 45% of all windows. An absolute floor is no better:
`E_lead < 0.1` is 3/16 wrong vs 10/92 right (23% precision), and the scorer simply fails outright on ~11% of
correct leaders.

## Result 2 — the fixable lists are exactly the ones where the signal is absent

Split the 16 wrong-formula leaders by whether the truth formula has a sampled candidate (i.e. whether *any* rank-1
rule could promote it):

| group | n | truth formula out-explains the leader | real margin (> 0.004) |
|---|---:|---:|---:|
| truth formula **not** in the union → unpromotable | 7 | **7/7** (ΔE +0.001 … +0.72) | 7 |
| truth formula in the union → promotable (the 50 priced lists) | 9 | **4/9** | **3/9** |

The seven lists where the signal is clean are exactly the seven where no candidate exists to promote. On the nine
lists where a rule *could* act, three are ties (`CHDGJSXGBVKFIF` and `JKBXTXMXBDJJQA` ΔE = 0.000 exactly,
`IGBHZHCGWLHBAE` +0.0037) and the rest are dominated by a third formula that explains even better. Oracle ceiling on
those 9 lists: +7.94 units/50 (= +0.041 board) — the prize is real and worth chasing, but not with this score.

## The three ideas (each = one exact change on p531r2b), priced

Cell 41 = the C2 cell (`analysis/deepseek/work/xf_nb_c41.py`). Every arm uses the cell's own insert
(`[chal, lead] + [t for t in L[1:] if t != chal]`), so prices are directly comparable to arm b. Idea 2 is the only one
whose measured price is not negative; it is exactly 0.00 (a veto that repairs a loss and cannot create a gain), which
is why it still does not earn a run.

### Idea 1 — formula-locked re-pick of rank 1 (the new one)

**Exact change.** In `_c2_neural`, arm `b`, replace the whole challenger block (lines 137–185, from `same = ...` to
`out.append(dict(...))`) with a formula-locked re-pick. The arm-a body is untouched:

```python
# cell 41, _c2_neural: insert directly after  fl = formula(lead)  and make arm b return here
        if arm == 'b':
            if fl is None:
                st['leader_formula_none'] += 1
                continue
            _fs = {}
            for _s in L[:25]:                       # best-ranked candidate of each formula in the list
                _f = formula(_s)
                if _f and _f != fl and _s not in _C2_BAD:
                    _fs.setdefault(_f, _s)
            if not _fs:
                st['no_alt_formula'] += 1
                continue
            _e = {f: _c2_expl(mid, f) for f in list(_fs) + [fl]}
            _f1 = max(_fs, key=lambda f: _e[f])     # best-explained other formula
            if _e[_f1] - _e[fl] < C2_EXPL_MIN:      # C2_EXPL_MIN = 0.10
                st['expl_gate'] += 1
                continue
            c = _fs[_f1]
            if key(c) is None or key(c) == key(lead):
                st['same_key_only'] += 1
                continue
            st['eligible'] += 1
            out.append(dict(mid=mid, lead=lead, chal=c, rank=L.index(c) + 1,
                            metric=round(_e[_f1] - _e[fl], 6), second=0.0, n_agree=1,
                            lib=round(lib.get(mid, 0.0), 4), branch='lock'))
            continue
```

with `C2_EXPL_MIN = 0.10` and `_c2_expl(mid, f)` = the intensity-weighted fraction of the molecule's peaks that match
a subformula ion of `f` (±2 ppm; heavy-atom subset + 0..H+3 H; carrier +prot / −prot by adduct sign), read from
`COMP/'test.parquet'` exactly as cell 33 already does, cached per `(mid, formula)`; the 2-tolerance sweep over the
3,060 (query, formula) pairs of this bench took 14.9 s, so one tolerance is ~30–40 s for 400 molecules.

**Price (50 priced lists, the 9 promotable wrong leaders).** 10 fires, **0 rescues, 5 breaks, −1.59 units**
(mean ΔMRR −0.032, board-equivalent **−0.008**). At δ=0: 32 fires, 24 breaks, −8.25 units. Halves −0.50 / −1.09;
2,000-draw bootstrap CI **[−3.10, −0.50]**; formula-shuffled control **−4.21 ± 1.22** (the formula signal is real —
shuffling it loses 2.6 more units — but the rule uses it in the wrong direction); jitter control: arm −1.46 vs
jitter-only −0.46 at the fit-selected λ = 0.2, i.e. **1.0 unit worse than jitter**. Zero rescues at every δ tried
(0, .05, .1, .2, .3, .5), for both the raw and the uniqueness-weighted score.

**Risk.** It breaks up to 24/50 correct leaders at δ=0 and still 5/50 at δ=0.1: the promoted formula is usually
correctly identified as "some formula explains better" but that formula is not the truth. Board-equivalent −0.008,
i.e. it would give back r2b's +0.004 twice over.

### Idea 2 — gate arm b's cross-formula rank-2 swap on the explanation score

**Exact change.** One condition inside `for c in same:` in `_c2_neural`:

```python
            if arm == 'b' and fl and formula(c) != fl:
                _e = {f: _c2_expl(mid, f) for f in (fl, formula(c))}
                if _e[formula(c)] - _e[fl] < C2_EXPL_MIN:      # C2_EXPL_MIN = 0.05
                    continue
```

**Price.** On the proxy the *ungated* cross-formula rank-2 swap fires 11/50, rescues **0**, breaks **5**, −2.50 units
(−0.013 board-equivalent); the gate (δ ≥ 0.05) removes 10 of the 11 fires including **all 5 breaks** (back to 0.00
units) at the cost of 0 rescues. That is the entire upside, and it is the only non-negative price in this report: it
repairs a loss, it cannot create a gain. And the 5 breaks are the near-tie population — 3 exact ties
(`E(challenger formula) = E(leader formula)`, ΔE = 0.000, truth = leader) and 2 within +0.04 — i.e. the gate's only
leverage is on the flag case where the neural agreement carries no formula information. Because the gate is
cross-formula-only it leaves same-formula arm-b fires untouched. On the shipped arm the effect is still **unpriceable**:
arm b fires 0/50 here, and on v69 the same 4/4 family is 11 fires **7 rescues**/1 break +3.0, so the gate would have to
remove the cross-formula share of those 7 rescues before it reached the 1 break.

**Risk.** The board already paid +0.004 for exactly this extension (r2b vs the same-formula arm), so gating it is a
conditional −0.004 (if the gate removes the cross-formula winners) to 0.000 (if it removes nothing, or only the ties).
Measured upside 0.00, measured downside 0.00 on the only bench that sees it — a slot spent on this cannot be
distinguished from a slot spent on nothing.

### Idea 3 — mass-error veto (adduct ppm)

**Exact change.** One condition in the same loop, using the query's own precursor and adduct:

```python
            if arm == 'b' and _c2_ppm(mid, formula(c)) is not None and _c2_ppm(mid, fl) is not None:
                if abs(_c2_ppm(mid, fl)) > abs(_c2_ppm(mid, formula(c))) + 5.0:
                    continue
```

`_c2_ppm(mid, f) = (neutral_mass(f) + carrier − precursor_mz) / precursor_mz × 1e6` with carrier `+prot` / `−prot`
by the adduct sign, precursor from `COMP/'test.parquet'`.

**Price.** 2 fires at a 0-ppm margin, **0 fires at ≥ 5 ppm**, 0.00 units. Consistent with `B_PARKED.md` §4: 5/22
wrong-formula leaders are > 9 ppm off, so the reach is ~1–2 fires per 195 lists, each worth ≤ +1 unit → **≤ +0.01
board, indistinguishable from zero** on a ±0.016 board.

**Risk.** ~0 (it is a veto on a 5-ppm-inconsistent leader, and 99.9% of adducts fit within 4.7 ppm), which is exactly
why it is not worth a slot: no measurable gain.

## Controls summary (50 priced lists)

| arm | fires | units | halves (md5) | bootstrap 95% | formula-shuffle (30) | jitter (λ fit, 100 draws) |
|---|---:|---:|---|---|---|---|
| lock, δ=0.10 | 10 | −1.59 | −0.50 / −1.09 | [−3.10, −0.50] | −4.21 ± 1.22 | arm −1.46 vs jitter −0.46 |
| swap, δ=0 | 11 | −2.50 | −1.50 / −1.00 | [−4.50, −1.00] | −3.57 ± 0.99 | arm −1.87 vs jitter −0.46 |
| swap (u), δ=0.05 | 3 | −0.50 | 0.00 / −0.50 | [−1.50, 0.00] | −2.25 ± 0.92 | arm −0.49 vs jitter −0.46 |
| ppm veto, 5 ppm | 0 | 0.00 | — | — | — | — |
| arm b as shipped (4/4) | 0 | 0.00 | — | — | — | — |

Every arm with reach fails the SKILL_RULE bar: bootstrapped CI at or below 0, both halves ≤ 0, and worse than its
jitter control (the ppm veto and the shipped 4/4 condition simply never fire, so they have nothing to price). The
formula-shuffled control is *more* negative than every arm, which is the honest positive in this report: the score does
carry formula information (worth ~2–2.6 units over shuffled labels), it is just not the information a rank-1 rule needs.

## Why NO-GO (mechanism)

A wrong-formula leader in this window is not a random other formula: it is a formula whose subformula mass set
already explains the spectrum as well as the truth's (ΔE = 0.000 in 3 of the 5 breaks, ≤ +0.04 in the other 2),
because the score saturates — 11% of window formulas explain 100% of intensity, and the leader's `E` equals the
window max in 44/108 windows. Where the score *is* informative (7/7) there is no candidate of the truth formula in the
list to promote. The remaining structure is the one the notebook already exploits: an untrained MS2 score cannot
separate formulas that are mass-degenerate, and the two formulas that compete for rank 1 here are mass-degenerate by
construction (±10 ppm window).

This also explains why the same score is useful as a *fusion* term inside a same-formula list (+0.065 MRR on the
241-isomer panel) and useless as a *cross-formula* arbiter: within a formula the score only orders isomers; across
formulas it has to decide between explanations of nearly equal likelihood.

## What would flip this

1. A formula-level score that is *not* saturated: penalise over-explanation explicitly (MIST-CF's fragment/neutral
   loss, or the graph-based `frag_rescore` rather than a composition subset). `frag_rescore` is already available in
   the notebook and could be pointed at the *runner-up formula's best candidate* as a formula arbiter — but
   `formula_eval/RESULTS.md` says it is 2.3–3.2× random when it has to pick among formulas, so I would first need a
   108-window check of `frag_new(truth formula best) − frag_new(leader)` before writing any cell.
2. An instrument that can price the shipped family: the v69 bench (195 lists) has 11 fires for arm b; the xf proxy
   has 0. Until a bench reproduces the 4/4 fire pattern, no gate on arm b can be priced at all.
3. A prior on the *candidate*, not the formula (e.g. the truth row is a duplicate of an `enveda-180` train row — the
   formula-free version of the same question). That is the direction the base already wins in.

## Files (all under `analysis/deepseek/work/`)

| file | content |
|---|---|
| `xf_price.py` | union build (108 queries), subformula scorer, formula map |
| `xf_E.py` → `xf_E.pkl` | `(query, formula)` → explained fraction / uniqueness at 2 and 4 ppm, 3,060 pairs, 14.9 s |
| `xf_diag.py` → `xf_diag_s2/s4/u2/u4.parquet` | argmax accuracy, false-alarm rate, saturation |
| `xf_wrongdetail.parquet` | the 16 wrong leaders with ΔE, truth rank, priced flag |
| `xf_rules2.py` → `xf_price_fixed.json` | the clean price grid for swap / lock / ppm |
| `xf_ctrl.py` → `xf_ctrl.json` | formula-shuffle, jitter (100 draws × 5 λ, fit-selected), md5 halves, bootstrap |
| `xf_armb.py` → `xf_armb.json` | the shipped 4/4 condition and its gated variants (0/50 fires) |
| `xf_floor.py` | absolute-plausibility veto ROC (3/16 vs 10/92) |
| `xf_expl_proto.py`, `xf_expl_tol.py`, `xf_soft.py`, `xf_norm.py`, `xf_hard2.py` | the earlier composition-only exploration (superseded; kept because the tolerance sweep is cited above) |
| `xf_nb_c41.py`, `xf_nbdec/` | decoded cell 41 and the decompressed notebook, used to fix the exact patch points |
