# MIST rank-1-only promotion (`a511-nist-mist1`): GO/NO-GO

**Base:** `a511-nist` 0.511 (LB ledger, ref 59076489). **Idea:** reopen.md rank 3 — promote the best-MIST-likelihood
candidate of the top 5 to rank 1 when it beats the leader by a margin; lock ranks 2-25.
**Offline judge:** `work/frigid/mist_rerank_fair_rows.npz` — 558 timsTOF hardbench molecules, leak-free (see §1).
**Verdict: NO-GO to deploy.** The offline test *passes* the stated bar at nine margins (§3), but the same
log-likelihood channel already ran at the head of 372 hidden lists and moved **0** leaders (§6), so the only
deployable form of this rule is provably inert on the data we have. What is worth spending is a **free diagnostic
run** (§8), not a promoting run.

---

## 1. What was re-scored, and why it is leak-free

| item | value |
|---|---|
| rows | `work/frigid/mist_rerank_fair_rows.npz` (2,674 molecules: **558 timsTOF**, 2,116 other instruments) |
| timsTOF stratum | 581/590 molecules are timsTOF, 9 Orbitrap; 558/590 usable (94.6%) |
| candidate lists | the baseline top 25 per molecule (`work/siteloc/baseline.parquet`) |
| score per candidate | Bernoulli log-likelihood of the candidate's own Morgan-r2-4096 bits under the fingerprint the fine-tuned MIST predicts **for that candidate's own formula** (the *fair* version — the first version used the truth's formula) |
| leak check | the fine-tune excluded all hardbench keys: **2,932/2,932** bench keys are in `work/mist_ft_ds/excluded_ik14.txt`. The harness's own copy of that assert is a no-op (`assert ... or True`), so I checked the key overlap directly rather than trusting it |
| base quality on the stratum | MRR 0.869, top-1 **0.781**; truth depth {1: 436, 2: 74, 3: 22, 4: 7, 5: 7} |
| metric | dMRR = mean over **all** molecules of (1/rank_new − 1/rank_base), 95% bootstrap CI clustered on molecule |

The same scoring code runs in the harness and in the deployed cell (`analysis/frigid/eval_ft.py::predict` and
`kaggle/p492-mist/cell_mist_rerank.py` use the same `feat.py`, the same `mist_ft_best.pt`, the same log-likelihood),
so the offline number and the hidden behaviour are not separated by an implementation.

## 2. The rule exactly as tested

```
leader = rank 1
cand   = scored candidates among the top 5
best   = argmax ll(cand)
if best != leader and ll(best) - ll(leader) > margin:      # margin in nats, or in within-list sd (z)
    new  = [best, leader, ...rest in their old relative order]
else:
    unchanged
```

Ranks 2-25 keep their relative order, so unlike the 2026-11-22 blend this rule **cannot churn the tail** — the
tail churn is where that run lost its 0.011.

## 3. Results — timsTOF holdout, top 5

| margin | promotions /100 | precision | harm | dMRR | 95% CI | bar met |
|---|---:|---:|---:|---:|---|---|
| 0 nats | 29.03 | 0.457 | 0.377 | +0.0173 | [−0.0048,+0.0393] | no |
| 0.5 | 28.67 | 0.463 | 0.375 | +0.0182 | [−0.0035,+0.0412] | no |
| 1 | 28.49 | 0.459 | 0.377 | +0.0173 | [−0.0042,+0.0401] | no |
| 2 | 27.96 | 0.468 | 0.365 | +0.0200 | [−0.0015,+0.0409] | no |
| 3 | 27.78 | 0.465 | 0.368 | +0.0188 | [−0.0031,+0.0397] | no |
| **5** | 26.34 | 0.490 | 0.340 | **+0.0250** | [+0.0035,+0.0470] | **yes** |
| **10** | 24.01 | 0.530 | 0.291 | **+0.0343** | [+0.0135,+0.0549] | **yes** |
| **20** | 21.33 | 0.538 | 0.277 | **+0.0337** | [+0.0145,+0.0514] | **yes** |
| **50** | 14.52 | 0.654 | 0.136 | **+0.0427** | [+0.0279,+0.0583] | **yes** |
| 100 | 9.14 | 0.725 | 0.039 | +0.0350 | [+0.0227,+0.0477] | **yes** |

In sd units (scale-free — the form I would actually deploy):

| z margin | promotions /100 | precision | harm | dMRR | 95% CI |
|---|---:|---:|---:|---:|---|
| 0.25 | 20.43 | 0.544 | 0.272 | +0.0337 | [+0.0163,+0.0524] |
| 0.50 | 16.31 | 0.615 | 0.165 | +0.0421 | [+0.0257,+0.0583] |
| **0.75** | 13.80 | 0.662 | 0.091 | **+0.0447** | [+0.0302,+0.0608] |
| **1.00** | 11.11 | 0.710 | 0.081 | **+0.0395** | [+0.0261,+0.0537] |
| 1.50 | 7.35 | 0.805 | 0.024 | +0.0315 | [+0.0198,+0.0430] |
| 2.00 | 6.09 | 0.824 | 0.029 | +0.0267 | [+0.0162,+0.0382] |

The margin is doing all the work: at 0 nats the rule is a coin flip (0.457 vs 0.377). Precision beats harm by
**1.8× at 10 nats, 1.9× at 20, 4.8× at 50, 8.8× at z=1.0**. Promotions are mostly rank-2 fixes: at 10 nats the
promoted molecules' base truth depth is {1: 39, 2: 58, 3: 16, 4: 5, 5: 7, ≥6: 9} — 71 correct promotions, 39 harms,
24 both wrong.

**Margin chosen in-sample is not the whole story.** Choosing the margin on k−1 folds and scoring the held fold
(CRC32 folds of the molecule id):

| folds | margins chosen | held-out dMRR (pooled, all molecules) | 95% CI |
|---|---|---|---|
| 2 | 30, 50 | **+0.0373** | [+0.0202,+0.0539] |
| 4 | 50, 50, 50, 50 | **+0.0427** | [+0.0273,+0.0593] |

Every fold is positive (per-fold +0.016…+0.063). So the offline result is not an artefact of one tuned constant.

**Top-25 version is worse:** letting the argmax come from the whole list adds junk — at 10 nats it is −0.0041
[−0.0262,+0.0192]; it only turns positive at 50 nats (+0.0258). Not the rule to run.

**Other instruments are negative, decisively:** on the 2,116 non-timsTOF molecules the same rule gives precision
0.19-0.23 against harm 0.44-0.47 and dMRR −0.049 (10 nats) to −0.015 (50 nats). The fingerprint channel is
timsTOF-specific; nothing in the cell can tell which instrument a hidden molecule is, so a hidden set with mixed
instruments dilutes the arm at best.

## 4. What the offline number means in LB points

The competition metric is mean MRR, so dMRR does not need a conversion: **+0.0395 (z=1.0) or +0.0427 (z=0.75)
would be +0.04 LB**, about 7 net rank-1 fixes per 100 molecules (28 of 400) at 0.71 precision.

For calibration, every other arm in this repo that showed a +0.04…+0.08 offline number transferred to ~0:

| arm | offline | LB |
|---|---|---|
| `rrk` | +0.0759 vs a GLACIER-only rerank | 0 runs ever; −0.0015 vs the full-feature reranker |
| **`mist_rerank` (this exact channel)** | **+0.0440 timsTOF** | **p492-mist 0.481 vs 0.492 = −0.011** |
| N-1c | −0.0033 panel | +0.001 |
| Ahmed Berat Özer long model | MRR 0.484 → 0.718 offline | −0.019 |
| NX isomer reranker | panel win | −0.058 |

An offline +0.04 here would be the largest single gain in the project's history (the 0.465 → 0.511 span took six
weeks of arms). Treat the number as an upper bound, not an expectation.

## 5. Where the offline gain comes from

The harness leader is the LGBM-OOF `A` pick. A challenger beats it in raw nats on **36.9%** of lists (31.9% by
>10 nats, 27.1% by >20), and beats it by >1 within-list sd on **13.4%**. Within-list sd of the log-likelihood is
large and variable (median 85.4 nats, q10 49, q90 122), which is why a *nats* margin is not portable: 10 nats is
0.20 sd on a tight list, 0.12 sd on a typical one and 0.08 sd on a loose one — the same constant means a different
rule on every molecule.

That is also why the deployable form is the **z** margin, and why §6 is the decisive test: the 2026-11-22 cell
imposed exactly a z-type head condition, and it never fired.

## 6. The transfer problem: the head channel already ran on the hidden set and moved nothing

`p492-mist` (ref 58693841) applied `z(-log rank) + 0.75·z(ll)` to every scored list. A rank-1 change there needs a
challenger with `(ll − ll[leader]) / sd > 0.687/0.75 = 0.916`, i.e. **a looser head condition than z = 1.0**.
The log: `scored 372, reordered 372, rank1_changed 0`. Score 0.481 vs 0.492.

| population | lists | cleared ~0.92 sd at the head | dMRR |
|---|---:|---:|---:|
| timsTOF harness (`A` leader) | 558 | **13.4%** (8.4% actually flipped at w=0.75) | +0.0440 |
| hidden test, 2026-11-22 | 372 | **0** (95% CL < 0.8%) | −0.011 |
| local smoke, 12 visible lists | 12 | 0 (11 reordered) | — |

With 372 lists and a 8.4% rate the expected number of head flips is 31; observing 0 is p ≈ 3·10⁻¹⁴. The
z-margin rule at z = 1.0 is a strict subset of that condition, so **on the hidden population it would have fired
on none of the 372 lists**. The obvious escape hatches do not apply: the cell's `LIB_MAX ≥ 0.9` gate removed only
28 lists; the same code path is used in both places; the smoke agrees; and the real lists I could score have the
same log-likelihood scale as the harness (the one visible list with a positive head gap implies an sd of ~90 nats,
against a harness median of 85.4).

The reading I believe: on hidden lists the leader is already the log-likelihood maximum — the non-library leaders
are produced by the dual-neural/GLACIER/ICEBERG fusion, which is itself a formula-conditional fingerprint matcher,
so a second fingerprint model has nothing to add at the head. On the harness the leader is an LGBM pick, and the
disagreements MIST exploits there simply do not occur. The mechanism is real offline and structurally unavailable
on the deployed lists.

**This is also why the nats margins are not a way around it.** A 20-nat margin is ~0.23 sd on a typical list, so
it is not bounded by the 0/372 observation; but its hidden fire rate is unmeasured, and the one hidden measurement
we do have says the head gap distribution is far more concentrated at 0 than the harness's (36.9% > 0 offline).
Betting on an unmeasured fire rate in the one channel that already returned 0 is not a bet I can justify.

## 7. Verdict against the stated criterion

The stated bar was: *some margin with ≥ 2 promotions per 100, dMRR CI above 0, precision well above harm.* That is
met at every listed margin from 5 nats upward and every z from 0.25 upward (§3), including with held-out margin
selection, so **the offline answer is GO**. The deployment answer is **NO-GO**, for reasons that sit outside the
offline criterion:

1. The scale-free form of the rule (z ≥ 0.75, the margins that actually produce the precision) is a **strict subset**
   of a condition that fired on 0 of 372 hidden lists.
2. The raw-nats form is not portable across lists (sd 49-122 nats); any margin picked offline is fitted to the
   harness's sd distribution.
3. On non-timsTOF spectra the same rule is strongly negative, and the hidden instrument mix is not observable.
4. The one real test of this exact feature channel lost 0.011; the offline number here would be the largest gain in
   the project's history, which no arm of this family has ever delivered.

Where it ranks: still **#3** in reopen.md, behind cespread (#1) and graft (#2) — both of which have a measured
mechanism that survives on the deployed lists. If a submission slot is scarce, spend it there.

## 8. What I would run instead (free, 1 slot, zero score risk)

Instrument the cell, do not promote:

```
MR_MARGIN_Z = 1.0e6        # never promotes -> submission identical to the base
log per list: n scored, sd(ll), (ll_best_top5 - ll[leader]) / sd, and the raw nats gap
log totals:  lists, scored, share with gap > 1 sd, share with gap > 20 nats
```

This costs the same ~3 min of compute as the real thing, changes no answer (the score is a free null), and answers
the only open question: **what is the head-gap distribution on the 372 non-library lists?** Decision rule, fixed in
advance: if ≥ 2% of lists clear 1 sd, run the promoting version at z = 1.0 with the numbers in §3 as the prediction;
if not, close the MIST fingerprint line for good.

## 9. What the notebook cell needs at run time

| item | requirement |
|---|---|
| assets | `mist_ft_best.pt` (289 MB, state_dict + config) and `feat.py` (5.7 KB), plus `src/mist` — all already in the private dataset `ditygr/casmi26-frigid-assets` (1.6 GB, of which only ~290 MB is used here) |
| code | the fine-tuned `ScaledMIST` (MIT licence) and `torch`; Kaggle's own wheels are enough (the 11-22 cell ran with the stock image) |
| data | `test.parquet`: `molecule_id, ms2_mzs, ms2_normalized_intensities, adduct, ionization_mode` — positive mode, adducts in `feat.ADDUCT`, first 8 spectra per molecule |
| candidates | the pipeline's own `submission.csv` (25 SMILES per molecule); formulas from `rdkit.Chem.rdMolDescriptors.CalcMolFormula` — **no truth, no library, no NIST** |
| gate | optional `LIB_MAX ≥ 0.9` skip (28/400 lists); with it, the cell is a no-op on class-1 answers |
| compute | **CPU is enough**: measured 0.50 s per molecule (8 molecules, 3.8 distinct formulas each, 0.13 s per formula) → **400 molecules ≈ 3.2 min**, ~1.5 GB RAM, GPU optional (`mist1_runtime.json`) |
| placement | after the external-library overlay and before the final audit cell, with a fail-safe that restores `submission.csv` on any exception (copy the 11-22 cell, `kaggle/p492-mist/cell_mist_rerank.py`) |

## 10. Files

| file | contents |
|---|---|
| `analysis/deepseek/mist1.md` | this report |
| `analysis/deepseek/mist1.json` | every grid cell (tims + np, top-5 + top-25, nats + z), CIs, held-out margins, blend check |
| `analysis/deepseek/mist1_test.py` | the re-score (primary deliverable script) |
| `analysis/deepseek/mist1_diag.json` | blend-transfer decomposition (head vs tail) |
| `analysis/deepseek/mist1_nnpop.json` | the same rule with `A_nnpop` leaders (shows the gain scales with leader room: +0.16 at 50 nats) |
| `analysis/deepseek/mist1_realgap.json` | head gaps measured on the 11 real test lists |
| `analysis/deepseek/mist1_geometry.json` | log-likelihood scale, harness vs real |
| `analysis/deepseek/mist1_runtime.json` | inference timing |

No Kaggle call, no web request, no push and no submission were made; every number here comes from local artefacts.
