NO-GO — the guard exists and is clean (V10(challenger) >= 2 x V10(leader), the arm-b constant: it drops the one measured harm and no measured gain on either r5 ordering), but the region's price after it is exactly 0.000 in both orderings, halves are 0/0, and neither control passes: it deletes fires rather than creating one, and on the production-like ordering it deletes arm a's only fire, which is the change the board already priced at -0.004 (`p531pos` 0.527 vs `p531s` 0.531). Ship it only as a rider on a cap test that is already going out.

# T14_ARMA — a guard for arm a (ICE-blind / neg-only), priced with the shipping code

Base `kaggle/p531wcap` (cell 41 is byte-identical to `p531r2b` for arm a). Bench: r5 clean 116 (`research/r1213/ft/hold_keys.txt` ∩ `work/r5_clean150.parquet`, `n1_leakfree.load_lists`), top 25, md5 halves 56/60, 2000-draw controls. Everything below executes the real cell: `work/t14_arma.py` execs the cell-41 text dumped from `p531wcap` and calls its own `_c2_neural('a', …)`; a verbatim copy of the arm-a loop (asserted to reproduce the real fire set and picked rank to 6 decimals on both orderings) supplies the per-fire features. No kaggle/ or HANDOFF.md edit, nothing pushed or submitted.

## Defaults rejected

1. **Loosen the gate so arm a can see the buried truth (3/4, k-of-4).** Closed twice: `t13_neg` priced it (one list, fit half structurally empty, p 0.09–0.19) and the board priced it (`r2d`, `r2x`, banany338 all tied or −0.004). And it is the wrong lever for this question — a guard can only delete fires, a gate can only add them, and the region has no fix for arm a to keep.
2. **A floor on the agreed margin (t13_blind Idea 1, `agreed >= 0.25`).** Already proposed, and it is dominated: measured here it takes the production-like ordering from −0.500 to 0.000 but leaves the san ordering at −0.024, because the hurt list's agreed margin is 1.603 there — above every plausible floor. The ratio guard below removes it on both orderings. So the "vote strength" family is not just spent, it is strictly worse.
3. **Adduct and number of spectra.** The two features the brief names are constants on this region: all 11 r5 blind lists carry exactly one spectrum and only `[M-H]-` (checked from `r5_spectra.parquet`). A test on either is a coin with one side, plus a 1/3 deletion on the hidden set (9 of 27 neg-only molecules have a single spectrum, 2 of 27 are `[M+CH2O2-H]-`), with no r5 evidence either way. Not built.
4. **Delete arm a on the region** (`p531pos`). Board −0.004, `t13_neg` Idea 2, no-go; kept here only as the reference the guard collapses to on one ordering.

## 1. The shipped arm a, by its own code

| ordering | fires | fix / hurt | units | halves (fit/test) | jitter mean / p95 | p |
|---|---:|---:|---:|---|---:|---:|
| `nnpop` (production proxy) | 1 | 0/1 | **−0.500** | 0.000 / −0.500 | −0.140 / 0.000 | 1.000 |
| `san` (subformula) | 9 | 0/1 | **−0.024** | 0.000 / −0.024 | +0.074 / +0.726 | 0.469 |

These reproduce `t13_neg`/`t13_blind` to the digit (1 fire and 9 fires, same lists, same ranks), so this is the shipping gate, not a re-implementation. The gate's own stats: `nnpop` 11 blind lists, 11 with a same-formula candidate, **1** with an agreed challenger; `san` 9. Both orderings put 0 fixes and 1 hurt in the region — arm a has no measurable upside on r5 under either ordering, which bounds every guard below.

## 2. The one harm is a class, not an accident

All 9 san fires and the single nnpop fire, with the feature that separates them (raw V10 = the `rc[0]`/`rl[0]` the cell already reads, not a z-margin):

| qk | half | truth | pick rank | V10 leader | V10 chal | ratio | ΔRR | guard 2.0 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| IODMEDPPCXSFLD (`nnpop`) | 1 | 1 | 2 | 0.6978 | 0.8272 | 1.19 | −0.500 | drop |
| IODMEDPPCXSFLD (`san`) | 1 | 6 | 13 | 0.4773 | 0.8272 | 1.73 | −0.024 | drop |
| KQWFHQGMRAXFAJ | 0 | 0 | 7 | 0.2426 | 0.3597 | 1.48 | 0.000 | drop |
| PSIRYXWQEOZQRA | 1 | 0 | 19 | 0.5855 | 0.6303 | 1.08 | 0.000 | drop |
| PXVJLADZHPMGEL | 0 | 0 | 5 | 0.0170 | 0.0767 | 4.53 | 0.000 | keep |
| AWHDVZWHFDKKGF | 0 | 0 | 5 | 0.0023 | 0.0599 | 26.2 | 0.000 | keep |
| NXGYEXKHKCVGSG | 1 | 0 | 14 | 0.0005 | 0.0188 | 34.8 | 0.000 | keep |
| IMYHPGUNXNZTII | 1 | 0 | 25 | 0.0022 | 0.2842 | 130.5 | 0.000 | keep |
| PLRPWVSWENVYGK | 1 | 0 | 4 | 0.0007 | 0.0911 | 130.8 | 0.000 | keep |
| GVQNVXICGHLXAI | 1 | 22 | 19 | 0.0014 | 0.2739 | 199.8 | 0.000 | keep |

The split is not a threshold artefact. Every kept fire overrules a leader the neural ensemble scored at 0.0005–0.017 ("the fusion put a wrong molecule first and the model agrees it is wrong"); every dropped fire overrules a leader scored 0.24–0.70 ("the model's own answer"). On the list where the bench can check, that reading is right: IODMED under `nnpop` has the truth at rank 1 and the highest leader score in the region. The same boundary, written the other way (`rl[0] <= 0.05 / 0.1 / 0.2`), fires the identical 6 lists and prices identically — a 14x plateau in absolute form, so the class is a 14x gap in leader score, not one number.

## 3. Guards measured (all 2-order, 2000 draws)

| guard | K | fires nnpop | fires san | units nnpop | units san | verdict |
|---|---|---:|---:|---:|---:|---|
| none (shipped) | — | 1 | 9 | −0.500 | −0.024 | baseline |
| **V10 ratio, `rc[0] >= K*rl[0]`** | 1.2 | 0 | 9 | 0.000 | −0.024 | no |
| | 1.5 | 0 | 7 | 0.000 | −0.024 | no |
| | **1.75 / 2.0 / 2.5 / 3.0** | **0** | **6** | **0.000** | **0.000** | plateau |
| V10/V9 z-margin ratio | 2.0 | 0 | 2 | 0.000 | 0.000 | knife-edge (one kept fire sits at 2.016) |
| agreed floor | 0.25 / 0.5 / 1.0 | 0 | 8 / 6 / 3 | 0.000 | −0.024 | keeps the harm on san |
| leader raw V10 >= t | 0.1 / 0.25 / 0.3 | 1 | 3 / 2 / 2 | −0.500 | −0.024 | backwards: the hurt has the highest leader |

Two more families need no run of their own, because §2 decides them: `n_agree >= 2` and any challenger-rank cap keep the harm on the production ordering (it has one candidate, at rank 2), and adduct / spectrum count have no variance in the region at all.

The ratio guard is the only family that is >= baseline on both orderings, and it is a plateau: every threshold from 1.75 to 3.0 gives the same fire set and the same price. 2.0 is the arm-b constant (`c13_c`), not fitted here. The edge is IODMED's san ratio 1.733, i.e. 15 % below the chosen value; KQWFH at 1.483 is a second, looser edge.

## 4. Price and controls

| ordering | fires | units | Δ vs shipped | per 116 | halves | jitter (same fire set) | exact deletion null |
|---|---:|---:|---:|---:|---|---:|---|
| `nnpop` | 1 → 0 | −0.500 → 0.000 | **+0.500** | +0.0043 (~+1 flip) | 0/0 | degenerate (0 fires) | p 1.000 (1 fire) |
| `san` | 9 → 6 | −0.024 → 0.000 | +0.024 | +0.0002 | 0/0 | mean +0.075, p95 +0.750, p 0.539 | p 0.333 (28/84 subsets) |

Both controls fail. The 2000-draw same-size jitter on the guarded san fire set averages +0.075, above the guard's 0.000 — six random rank moves in this region would have done better. The exact deletion null (every same-size random drop from the 9 shipped fires, 84 subsets) gives p 0.333, because 3 of 9 lists carry the whole effect. On `nnpop` both controls are one-element sets and say nothing. Halves are 0/0 on both orderings: the fit half holds no truth in the region at all (all four fit-half lists have the truth absent from the top 25 under `san`; `t13_neg`, "the fit half is dead on the primary order").

## Idea 1 — V10-ratio guard on arm a (best available; do not spend a slot)

Cell index **41** of `kaggle/p531wcap`, insertion after line 165 (inside the candidate loop, immediately after the arm-b clause, so it uses the same `rc`/`rl` the cell already computes):

```python
            if arm == 'b' and not fused > 0:
                continue
```
becomes
```python
            if arm == 'b' and not fused > 0:
                continue
            if arm == 'a' and not (rc[0] >= 2.0 * rl[0]):   # t14 V10-ratio guard: never overrule a leader V10 scored
                continue
```

One clause, candidate level, so a list may still fire on a lower-ranked candidate that passes (on r5 none does: every dropped list's fallback ratios are 1.02–1.50, max 1.50). Arm b and arm c are untouched (`arm == 'a'`), the cap stays 15 and does not bind (6 < 15), and no new helper or file read is added.

Price as in §4: absolute 0.000 in both orderings; relative +0.500 (`nnpop`) / +0.024 (`san`). Not a GO because it creates nothing — the region's only truth a swap can improve is `PGFQVSUSZHWQKV` (rank 4 on `san`, rank 1 on `nnpop` where it needs no swap), and reaching it from rank 4 needs the 3/4 gate arm a does not have. No filter on a 4/4 fire can do it.

Risk, four ways:

- **Every unit of the price is one list in the test half.** The fit half holds no truth in the region, so halves 0/0 is structural, not bad luck. Nothing about this can pass a both-halves test before 12-14.
- **On the production-like ordering the guard fires nothing on the region**, i.e. it is `p531pos` for the 11 lists the bench can see — the change the board already scored −0.004. If the hidden ordering behaves like `nnpop` (gate rate 1/11), the guard gives back the flip.
- **The credited +1 flip may sit in the dropped class.** The board's `p531s` 0.531 → `p531pos` 0.527 says keeping all arm-a fires is worth a flip. The guard keeps 6 of 9 on `san`, but the class it keeps is the leader≈0 class; a credited flip that came from overruling a well-scored leader (an IODMED mirror image) is exactly what it deletes. Unresolvable on this bench.
- **The bench's blind region is only the negative-mode hole.** All 11 r5 blind lists are neg-only (`t13_blind` §1), so the guard is unmeasured on the hidden blind lists that are blind for another reason (over-budget or unsimulable adduct, positive mode). On the 27 hidden neg-only molecules: ~2–3 fires if the hidden gate rate is `nnpop`-like (all dropped), ~22 if it is `san`-like (about 15 kept, which would start to sit on the cap).

What would flip it to GO: a kept fire that fixes a truth (none exists on r5 in either ordering), a fit-half truth in the region (none), or a second independent bench that can see positive-mode blind lists. None is available without the leaky finals.

Checks on what I kept: it could not be a rule for another project (arm a exists only because ICEBERG/GLACIER leave a hole, and the question is what to do inside that hole); it is not the first thing most would try (a looser gate, a margin floor, a cap and "delete arm a" are, all above); and it fits here in one sentence — the region's harm is entirely a high-confidence leader being overruled, which is exactly what the arm-b V10 ratio already guards against.

## Files

- `work/t14_cell41.txt` — the cell-41 source dumped from `kaggle/p531wcap` (337 lines; generated by `work/t14_dump.py`).
- `work/t14_arma.py` — parity price of the shipped `_c2_neural('a', …)` on both orderings + the verbatim candidate table; `work/t14_arma.json`.
- `work/t14_raw.py` — per-fire raw V10 leader/challenger, ratio, and the fallback ratios used in §2.
- `work/t14_guard.py` — every guard in §3, each by re-exec'ing the cell text with one inserted clause; `work/t14_guard.json`.
- `work/t14_control.py` — plateau edges, per-fire ratios, fallback ratios; `work/t14_control.json`.
- `work/t14_delctrl.py` — exact same-size deletion null (84 subsets); `work/t14_delctrl.json`.
- `work/t14_leaderlow.py` — the absolute-form cross-check (`rl[0] <= 0.05/0.1/0.2`); `work/t14_leaderlow.json`.
- `work/t14_peek.py` — region composition: 11 lists, one spectrum each, all `[M-H]-`.
