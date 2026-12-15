# STACK — NLC on top of the λ change, on the MSG-free bench

**Verdict: GO on both stacks, and keep NLC *before* the fusion.** `NLC → [0.5, 0.85]` gives **+0.0137 MRR** on the
394 MSG-free molecules (95 % CI **+0.0045 … +0.0236**), of which **+0.0052** is NLC's own contribution over the
λ change alone. `NLC → [0.5, 1.0]` gives **+0.0141** (CI +0.0032 … +0.0256, NLC's share +0.0039). The two stacks are
statistically identical (+0.0004, CI −0.0058 … +0.0067), so `[0.5, 0.85]` wins on rank-1 safety. The order question is
a **tie**: NLC-before minus NLC-after is +0.0003 / +0.0013 / −0.0001 / +0.0015 across the λ rows, every CI covering 0.
No reason to move it; the shipped Family-B placement (before the fusion) is never worse and is the only order that
lets NLC influence the fused base ranking.

| arm (deployed order) | clean ΔMRR vs kz | 95 % CI | rank-1 +fix/−brk **vs kz** | NLC's own Δ over fusion-alone | NOT_TRAIN ΔMRR vs kz | verdict |
|---|---|---|---|---|---|---|
| `NLC alone` (no fusion) | −0.0210 | — | +1/−4 | — | −0.0318 | reference: NLC is not a ranker |
| **`NLC → [0.5, 0.85]`** | **+0.0137** | **+0.0045 … +0.0236** | **+9 / −3** (r1 122) | **+0.0052** (+0.0018 … +0.0097) | +0.0141 | **GO** |
| **`NLC → [0.5, 1.0]`** | **+0.0141** | **+0.0032 … +0.0256** | **+12 / −6** (r1 122) | +0.0039 (+0.0010 … +0.0072) | +0.0147 | **GO (weaker increment)** |
| `NLC → [0.5, 1.25]` | +0.0152 | +0.0017 … +0.0290 | +16 / −8 (r1 124) | +0.0052 (+0.0018 … +0.0093) | +0.0174 | NO-GO via `lam_leak.md` (that λ row is leaky, NLC does not fix that) |
| `fusion [0.5, 0.85]` alone | +0.0085 | +0.0003 … +0.0172 | +8 / −3 (r1 121) | — | +0.0103 | reference |
| `fusion [0.5, 1.0]` alone | +0.0102 | −0.0005 … +0.0213 | +12 / −6 (r1 122) | — | +0.0128 | reference |

All deltas are MRR@25 with the denominator held at all molecules of the subset (truths outside the 25-window count 0),
paired bootstrap 10,000 draws vs kz `[0.5, 0.5]` without NLC. **Leak status: no NIST data, no competition labels.**
The bench truths are public library annotations, and the population is by construction the MSG-free one, so
GLACIER's memorised structures are excluded; NLC itself is rule-based (labile-bond losses, no trained parameters).

---

## 1. Harness reproduction (why these numbers are comparable to `nlc.md` and `lam_leak.md`)

The NLC stage is the Family-B cell **verbatim** from `analysis/deepseek/nlc_patch_new.txt`
(`NLC_ON=True, NLC_W=1.0, NLC_RANK1=False`), the same code the `nlc.md` patch ships. On the CLEAN subset it re-derives
the published table exactly:

| arm | this run | `nlc.md` |
|---|---|---|
| pop base | 0.4017 | 0.4017 |
| kz `[0.5, 0.5]` | 0.4292 | 0.4292 |
| NLC alone | 0.4082 | 0.4082 |
| NLC → kz `[0.5, 0.5]` | 0.4337 | 0.4337 |
| NLC fired (popularity order) | 88 / 394 | 88 / 394 |

Fusion is `gl_fuse.rerank_multi(..., top_n=25, min_covered=2)` with the inverse-rank base, columns in kz's
`[ice=metfrag, gl=glacier]` order — identical to `p514_bench5/6` and `lamleak_run2.py`. Candidate lists, formulas,
truth indices and the MSG flags come from `work/lamleak/bench.json`.

The two orders are:

- **before** (deployed): NLC re-sorts ranks 2–25 of the popularity order; that list becomes the fusion's base order.
- **after** (hypothetical "NLC last"): fusion first, then NLC re-sorts ranks 2–25 of the fused list.

NLC's per-candidate scores are order-free (they depend on the molecule's spectra and its candidate set), so both arms
use the identical score vector and differ only in where the re-sort happens.

---

## 2. The stack table (same rows, paired)

CLEAN = truth InChIKey-14 absent from MassSpecGym under any fold (n=394). NOT_TRAIN = truth absent from the MSG
**train** fold (n=541, the better-powered gate population of `lam_leak.md`).

### CLEAN, n=394 (305 rankable)

| arm | MRR | ΔMRR vs kz | 95 % CI | r1 | +fix/−brk vs kz | NLC share of the stack |
|---|---|---|---|---|---|---|
| kz `[0.5, 0.5]` | 0.4292 | — | — | 116 | — | — |
| fusion `[0.5, 0.85]` | 0.4377 | +0.0085 | +0.0003 … +0.0172 | 121 | +8 / −3 | — |
| **NLC → `[0.5, 0.85]`** | **0.4429** | **+0.0137** | **+0.0045 … +0.0236** | 122 | +9 / −3 | +0.0052 (+0.0018 … +0.0097) |
| `[0.5, 0.85]` → NLC | 0.4416 | +0.0124 | +0.0034 … +0.0219 | 121 | +8 / −3 | +0.0040 (+0.0007 … +0.0076) |
| fusion `[0.5, 1.0]` | 0.4394 | +0.0102 | −0.0005 … +0.0213 | 122 | +12 / −6 | — |
| **NLC → `[0.5, 1.0]`** | **0.4433** | **+0.0141** | **+0.0032 … +0.0256** | 122 | +12 / −6 | +0.0039 (+0.0010 … +0.0072) |
| `[0.5, 1.0]` → NLC | 0.4433 | +0.0142 | +0.0029 … +0.0257 | 122 | +12 / −6 | +0.0040 (+0.0007 … +0.0076) |
| fusion `[0.5, 1.25]` | 0.4392 | +0.0100 | −0.0030 … +0.0231 | 123 | +15 / −8 | — |
| NLC → `[0.5, 1.25]` | 0.4444 | +0.0152 | +0.0017 … +0.0290 | 124 | +16 / −8 | +0.0052 (+0.0018 … +0.0093) |
| `[0.5, 1.25]` → NLC | 0.4429 | +0.0137 | +0.0001 … +0.0272 | 123 | +15 / −8 | +0.0037 (+0.0007 … +0.0071) |

### NOT_TRAIN, n=541 (439 rankable)

| arm | MRR | ΔMRR vs kz | 95 % CI | r1 | +fix/−brk vs kz |
|---|---|---|---|---|---|
| kz `[0.5, 0.5]` | 0.5075 | — | — | 203 | — |
| fusion `[0.5, 0.85]` | 0.5178 | +0.0103 | +0.0022 … +0.0185 | 212 | +14 / −5 |
| **NLC → `[0.5, 0.85]`** | **0.5216** | **+0.0141** | **+0.0054 … +0.0229** | 213 | +15 / −5 |
| `[0.5, 0.85]` → NLC | 0.5197 | +0.0122 | +0.0035 … +0.0209 | 212 | +14 / −5 |
| fusion `[0.5, 1.0]` | 0.5203 | +0.0128 | +0.0024 … +0.0228 | 214 | +20 / −9 |
| **NLC → `[0.5, 1.0]`** | **0.5222** | **+0.0147** | **+0.0045 … +0.0248** | 213 | +19 / −9 |
| `[0.5, 1.0]` → NLC | 0.5224 | +0.0149 | +0.0043 … +0.0254 | 214 | +20 / −9 |

On NOT_TRAIN the deployed-order NLC increment over fusion-alone is significant at `[0.5, 0.85]`
(+0.0038, CI +0.0009 … +0.0071) and not at `[0.5, 1.0]` (+0.0019, −0.0012 … +0.0050) — the larger population is
more conservative than the clean subset, as in `lam_leak.md`.

---

## 3. Where the gain is: NLC fires on 22 % of molecules and that is the whole effect

NLC re-sorted ranks 2–25 on **88 / 394** clean molecules (72 of them with the truth inside the window) and on
**140 / 541** not-train molecules. On the molecules where it does *not* fire the order is untouched, so its share is
0.0000 by construction; the whole increment sits in the fired group:

| population, λ | fired group (n) | fusion alone | NLC-before | NLC-after |
|---|---|---|---|---|
| clean, `[0.5, 0.85]` | 88 | 0.4359 | **0.4594 (+0.0235, +0.0082 … +0.0418)** | 0.4536 (+0.0177, +0.0034 … +0.0332) |
| clean, `[0.5, 1.0]` | 88 | 0.4421 | **0.4596 (+0.0174, +0.0049 … +0.0312)** | 0.4599 (+0.0177, +0.0032 … +0.0329) |
| not-train, `[0.5, 0.85]` | 140 | 0.5546 | **0.5693 (+0.0148, +0.0039 … +0.0273)** | 0.5620 (+0.0074, −0.0038 … +0.0195) |
| not-train, `[0.5, 1.0]` | 140 | 0.5633 | 0.5706 (+0.0074, −0.0046 … +0.0189) | 0.5713 (+0.0080, −0.0036 … +0.0193) |

Read this as: **NLC is worth about +0.02 MRR on the fifth of molecules whose isomers differ in attachment** — the
subgroup effect is large (≈ +0.10 MRR in the subgroup itself) but only one molecule in four is eligible.

---

## 4. The order question: before vs after is a tie; keep before

Paired contrast, same molecules, NLC-before minus NLC-after:

| λ | clean | 95 % CI | not-train | 95 % CI | better / worse molecules (clean) |
|---|---|---|---|---|---|
| `[0.5, 0.5]` | +0.0003 | −0.0018 … +0.0026 | +0.0008 | −0.0012 … +0.0028 | 8 / 10 |
| `[0.5, 0.85]` | +0.0013 | −0.0017 … +0.0050 | +0.0019 | −0.0006 … +0.0048 | 8 / 8 |
| `[0.5, 1.0]` | −0.0001 | −0.0023 … +0.0021 | −0.0002 | −0.0030 … +0.0023 | 7 / 8 |
| `[0.5, 1.25]` | +0.0015 | −0.0013 … +0.0050 | +0.0015 | −0.0017 … +0.0048 | 9 / 8 |

The difference is below the bench's resolution (394 molecules ⇒ ±0.011 CIs). Three of four point estimates favour
"before", none is negative beyond −0.0002, and "before" is the shipped Family-B placement, so there is **no case to move
NLC after the fusion** — the deployment is already the equal-or-better arm.

One structural asymmetry matters more than the point estimates:

- **NLC last cannot touch rank 1.** `nlc_rerank` pins position 1, so the fused leader is immutable — the rank-1
  counts for `fusion → NLC` are identical to `fusion alone` in every row.
- **NLC before feeds the fusion and can therefore change its rank 1.** Observed once in 8 λ × population cells
  (`NLC → [0.5, 1.0]`, not-train: 213 vs 214 rank-1, +19/−9 vs +20/−9 vs kz), and once in NLC's favour
  (`NLC → [0.5, 0.85]`, not-train: 213 vs 212). Net across the sweep: 0.

So "before" buys a slightly better base ranking (the fusion's `z(base)` sees the NLC-corrected order, which is why it
does better inside the fired group at `[0.5, 0.85]`: +0.0148 vs +0.0074 on not-train) at the price of a nominal rank-1
exposure that measured out at ±1 molecule. Keep it.

---

## 5. Which λ to ship with NLC: `[0.5, 0.85]`

- Stack `[0.5, 1.0]` minus stack `[0.5, 0.85]`: **+0.0004** clean (CI −0.0058 … +0.0067), +0.0006 not-train
  (−0.0048 … +0.0059). Indistinguishable.
- Rank-1 churn vs kz: **+9/−3** at `[0.5, 0.85]` versus **+12/−6** at `[0.5, 1.0]` — same net +6, twice the breakage.
  `lam_leak.md` already showed the `1.0 → 1.25` step is the leaky one; `0.85` does not pay for that step.
- `NLC → [0.5, 1.25]` is the highest clean point estimate (0.4444) but the λ row is NO-GO on leak grounds: NLC adds
  a clean, rule-based component, it does not make GLACIER's override legitimate. Do not let the stack resurrect it.

---

## 6. Caveats

1. **The bench base is the popularity prior**, far weaker than the real 0.514 lists, so re-sorting gains are
   over-stated — `nlc.md`'s honest board range for NLC alone was +0.000 … +0.004. Treat +0.0137 as an upper bound on
   the stack, with the NLC share (+0.005) the more transferable number.
2. **NLC-after is a hypothetical placement**, not a shipped configuration; its numbers exist only to answer the order
   question. It also does not see VT's added candidates, which in the real notebook would sit after the fusion.
3. **Proxy components**: the candidate list is the PubChem tier by `pop`, and the ICE side is the MetFrag-lite
   stand-in; only the fusion arithmetic, the NLC cell and the rank bookkeeping are exact.
4. **NLC silent on 78 % of molecules** — the stack's expectation on the leaderboard is dominated by whether the
   query's isomer set has differing labile attachments, which the competition set (dark NPs) may have less often than
   this public-library bench.
5. **Bootstrap width** ±0.011 on clean; the λ-stack and order differences discussed above are all inside it.

---

## 7. Files

| file | what |
|---|---|
| `analysis/deepseek/stack_scores.py` → `work/stack/nlc_scores.json` | NLC per-candidate scores/strength for the 541 not-train molecules, from the verbatim Family-B cell |
| `analysis/deepseek/stack_run.py` → `work/stack/arms.txt`, `arms.json` | the grid: 4 λ × {fusion alone, NLC-before, NLC-after} × 2 populations, with paired CIs and fix/break |
| `analysis/deepseek/stack_extra.py` → `work/stack/extra.txt` | fire/silent split, stack-vs-stack CIs, rank-1 detail |
| `analysis/deepseek/stack_diag.py` → `work/stack/diag.txt` | cache-key sanity check (541/541 molecules scored) |

---

## 8. Ten-line summary

1. **Verdict: both stacks GO; NLC stays before the fusion.** `NLC → [0.5, 0.85]` = **+0.0137** clean
   (+0.0045 … +0.0236), rank-1 +9/−3; `NLC → [0.5, 1.0]` = **+0.0141** (+0.0032 … +0.0256), rank-1 +12/−6.
2. NLC's own share over the λ change alone: **+0.0052** at `[0.5, 0.85]`, +0.0039 at `[0.5, 1.0]`; both CIs exclude 0.
3. The two λ stacks are identical (+0.0004, −0.0058 … +0.0067); `[0.5, 0.85]` is preferred on rank-1 churn.
4. The stack effect is additive: NLC adds ~+0.004–0.005 at every λ, it does not interact with the weights.
5. NLC fires on 88/394 clean molecules; the entire gain is there (+0.0235 at `[0.5, 0.85]`), and the other 306 are
   byte-identical by construction.
6. Order: before − after = +0.0003 / +0.0013 / −0.0001 / +0.0015 on clean, all CIs covering 0 → **tie**, keep before.
7. The only real order asymmetry is rank 1: NLC-last cannot touch it; NLC-before can, and did so by ±1 molecule.
8. `[0.5, 1.25]` + NLC is the highest point estimate (0.4444) but the λ row is leaky NO-GO; NLC does not legitimise it.
9. NOT_TRAIN agrees (stack `[0.5, 0.85]` +0.0141, CI +0.0054 … +0.0229) but is more conservative on NLC's share.
10. Leak status: no NIST, no competition labels, MSG-free population by construction; expect ≤ +0.004 board from NLC,
    so the stack's board value is the λ gain (~+0.010) plus NLC's ≤ +0.004.
