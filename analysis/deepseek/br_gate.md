GO

# BR_GATE — which gate boundary on p531r2b can reach more lists, and what it costs

One boundary pays: the `weak is False` filter in cell 41's `sel` (idea 1). The four boundaries the
task names do not: both lib-guard moves tie their jitter control, the caps are worth exactly zero on
their own, and the VT stratum cannot be priced on any truth-known list at all.

Everything below is priced on `analysis/deepseek/work/web1208_v69_* + r13_fires.parquet`, 195
lists, md5 50/50 halves, jitter = same region, same fire count, same move, 2000 draws, CI =
bootstrap over fires. Scripts and raw output: `analysis/deepseek/brg/price_{guard,cap,tail,struct,arm,weak}.{py,txt,json}`.

Deviation from the brief, stated up front: the leak-free r5/r8 benches cannot price a **lib**
boundary — `r5_pool_cands_tims.parquet` carries `qk, ck, smiles, src, pop`, no library match, and
`r5_scores_300.pkl` carries only the six neural members. The lib guard exists nowhere in those
files. v69 is the only bench with a per-list `lib`, so it is the only place the question can be
answered. v69 is enveda-np-examples and leak-inflated, which biases *toward* finding a gain; a null
there is the conservative direction.

## Defaults rejected

Written before the first number:

1. **Sweep the threshold on the public board.** Rejected: the board is 400 molecules, ~1/3 public,
   and one swap is worth +0.004; any boundary move is at or below that resolution, so a board sweep
   returns noise. Bench first, board only as the final single-arm check.
2. **Move the boundary that touches the most lists.** Rejected: reach and value are unrelated here.
   The biggest reach is VT's stratum (155/195 lists) where no truth-known price exists; one of the
   smallest (the cap, 0 lists today) is worth 0.00.
3. **Price the moves on the 12 visible lists because their truth is known.** Rejected: all 12 have
   `lib = 1.0`, i.e. the answer *is* the library entry. In that region the swap and VT are wrong by
   construction — VT replaces the parent with a single-step derivative, which is the whole point of
   the tier. They price code behaviour, not value.

## What the audits say each stage touches (real 400-row commit, `work/out_gnet`)

| stage | gate | touched | top-1 changed |
|---|---|---|---|
| e160 overlay | `n_lib_protected` | 12 protected, `fc_changed` 10 | `fc_r1_moved` 1 |
| e180x NP tier | none | 12 lists | **10** |
| aprior | `APRIOR_KEEP1` | 12 lists | 0 |
| fr3to25 | ranks 1–2 locked | 12 lists, 198 candidates moved | `rank3_changed` 7 |
| apex extlib | MASS/EXTLIB taus | 0 hits in 400 | 0 |
| C2 swap arm a (ICE-blind) | `lib < 0.825`, no isomer | 1 list, **0 eligible** | 0 |
| C2 swap arm b (ICE-covered) | `lib < 0.825`, 4/4 | 11 lists, 4 eligible, 4 fired | 4 fired, 0 were the truth |

`n_lib_protected = 12` counts the 12 *active* molecules, not 12 of 400 — the hidden rate of
`lib ≥ 0.825` is unknown and is more likely bench-like (45/195), so the guard is a first-order
knob, not a 3% edge.

The 4 arm-b fires are all `lib = 1.0` because the commit run sets `guard = None` (`# commit: the
visible molecules are library-matched`). So **100% of the swap fires ever observed sit in the region
the 0.825 guard excludes**, and on those 4 lists the truth ended at ranks 4, 4, 7 and out of the top
25 — the chosen challenger was the truth on none of them. That is a sample of the guard's *excluded*
region, not of the region it admits, but it is the wrong sign for anyone arguing to open it.

## Idea 1 (GO) — let the 4/4 rule fire on weak lists

One line in cell 41:

```python
sel = fires[C2_ARM] + [x for x in fires['b'] if x.get('weak') is False and x['mid'] not in sets[C2_ARM]][:15]
# ->
sel = fires[C2_ARM] + [x for x in fires['b'] if x['mid'] not in sets[C2_ARM]][:30]
```

`fires['b']` already carries the 4/4 agreement and the ICE-coverage test; the only thing being
removed is the weak flag, and the `[:30]` is needed because admitting weak lists grows the b pool
from 11 to 18.

Price (195 leak-free lists, `price_weak.txt` / `price_guard.txt`):

- add-on alone: **+2.00 units**, 7 weak fires, **5 rescues / 1 break / 1 neutral**;
- whole arm 14 → 21 fires, +3.50 → **+5.50 units**, 14 resc / 3 brk;
- jitter over the 150-list region: mean −0.34, **p95 +2.50** → passes at +5.50;
- halves: fit +2.50, test +3.00 (both positive).

At the project's own calibration (`R3_FOR_MAIN`: V0 = +3.0 units on this bench, +0.004 on the
board) +2.0 units is about **+0.003 public**, i.e. 0.531 → 0.534.

Risk: one break in the 7 added fires, and a bootstrap of 7 is wide; the weak stratum's base rate
favours rank 1 (35 of 71 truths are already first), so a wrong fire there costs 0.5–1.0; v69 is
leak-inflated, so the true rate is lower. It is also invisible in a commit run: the audit's
`fired_weak = 0` and all 12 visible lists are `weak = False`, so no commit can confirm it — only a
hidden rerun can. The `[:30]` is a no-op until the pool exceeds 15 (today the a and b pools are 3
and 11), so if anything is reverted, revert the weak filter, not the cap.

This is the same line as `research/r1210/R3_FOR_MAIN.md` probe 2 (priced there at +2.0 units, 5/1).
It reproduces independently. The new information is in the two rejections below.

## Idea 2 (rejected) — open the lib guard to 0.90

Change `C2_LIB_GUARD = 0.825` → `0.90` (`price_guard.txt`):

| region | lists | fires | resc/brk | net | jitter p95 |
|---|---|---|---|---|---|
| current `lib < 0.825` | 150 | 21 | 14/3 | +5.50 | +2.50 |
| added band `[0.825, 0.90)` | 32 | 2 | 1/0 | **+0.50** | **+0.50** |
| added band `[0.825, 1.0)` | 45 | 3 | 2/0 | **+1.00** | **+1.00** |

Both additions tie their own jitter p95 exactly, so neither beats the control. 15 of the 32 band
lists have the truth at rank 1 (22 of 45 for the full opening), so every extra fire is a coin flip
against a −0.5/−1.0 break. Independent agreement: `R3_FOR_MAIN` V5 (the same 45-list region) =
+1.0, CI [0, +2.5], jitter p95 +0.5, marked "too few".

The 0.90 family (`MASS_LIB_TAU`, `EXTLIB_LIB_TAU`, `N1C_LIB_SHIELD`, `APRIOR_PROTECT_LIB`) moves on
the same band: 0.90 → 1.0 adds 13 lists and 1 fire (+0.5 net, jitter p95 +0.5), and 0.90 → 0.825 is
the 32-list band above. Risk of moving any of them: the only lists where the swap is measurably
wrong (lib = 1.0, 0/4) sit one notch past the same threshold.

## Idea 3 (rejected) — VT `strat: 'notrestpos'` → `'all'`

No leak-free price exists (the bench has no derivative generator), and the ceiling is small while
the downside is not. On the weak stratum the 36 truths sitting at ranks 2–16 are worth 13.3 units
today and at most **+22 units** if every one of them moved to the front, while 35 of the 71 weak
lists already have the truth at rank 1. A wrong insert demotes those 35: **−17.5 units** if it only
pushes rank 1 to rank 2, **−35 units** if it pushes it out of the top 25 — so a weak-reaching rank-1
stage has to be right on **44–61% of its inserts just to break even**, and VT inserts at slot 1, not
in the tail (on the 12 visible lists rank 1 changed on 12/12). Risk: −0.01 to −0.02 public on the
downside, no measurement to justify it.

The STRAT boundary (`STRAT_GROUP = 'weak'` → `'nonweak'`, or `STRAT_ON = False`) is the same
stratum and the same arithmetic in reverse: it would let the overlay/AN2/fusion stages back onto
the 71 weak lists, where they face the same 22-up / 17.5-to-35-down bet, and it throws away the one
measured board win in this area (0.524 → 0.526). No.

## The caps are not a boundary (0.00, no arm)

Under the real selection structure (`price_struct.txt`) the a pool is 3 fires and the b non-weak
pool is 11 — both below 15. `C2_CAP = 15` and the `[:15]` tail **never bind on the bench**, and the
real run fired 0 (arm a) and 4 (arm b). Cap 15 → 30 is worth exactly **+0.00**, and removing it
entirely is also +0.00. The flat-cap version of this sweep (+2.50) is an artifact of capping all 21
fires, which cell 41 does not do.

The stated reason for the lower cap is also inverted on the bench (`price_arm.txt`): the cap
truncates the covered arm, but covered fires rescue at 12/18 with a 0.11 break rate, while blind
fires rescue at 2/3 with a **0.33** break rate. The safer arm is the one being cut.
