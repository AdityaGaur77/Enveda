# LAMLEAK — is the lambda bench leaky?

**Verdict: YES, leaky — and the leak is the whole case for the part of the sweep above `lam_gl = 1.0`.** The headline
`[0.5, 1.25]` gain of **+0.0356** shrinks to **+0.0100** on the 394 bench truths that are not in MassSpecGym at all
(3.6× smaller), and its fix:break ratio falls from **4.8:1 → 1.9:1**. GO on `[0.5, 0.85]` and `[0.5, 1.0]`;
NO-GO on `[0.65, 0.65]`, `[0.5, 1.25]` and `[0.35, 0.65]`.

| λ pair | clean-subset ΔMRR (n=394) | 95 % CI (paired bootstrap, 10k) | rank-1 fixed/broken | verdict |
|---|---|---|---|---|
| `[0.65, 0.65]` | +0.0036 | −0.0044 … +0.0119 | 5 / 4 | **NO-GO** — fails gate 1 (CI lower −0.0001 on the n=541 population) |
| `[0.5, 0.85]` | +0.0085 | **+0.0002 … +0.0176** | 8 / 3 | **GO** — only row whose clean CI excludes zero outright |
| `[0.5, 1.0]` | +0.0102 | −0.0004 … +0.0216 | 12 / 6 | **GO (borderline)** — largest clean point estimate; CI grazes zero, p=0.030 |
| `[0.5, 1.25]` | +0.0100 | −0.0029 … +0.0236 | 15 / 8 | **NO-GO** — fails gate 2 and gate 3: the step past 1.0 is worth −0.0002 on clean rows |
| `[0.35, 0.65]` | −0.0017 | −0.0055 … +0.0024 | 1 / 0 | **NO-GO** — negative |

Decision rule, fixed in `lamleak_run2.py` before the numbers were read, three gates:

1. **Primary gate — `NOT_TRAIN`** (n=541: truth absent from the MSG *train* fold, i.e. + the val/test molecules, which
   GLACIER also has not been fitted to). GO requires a 95 % paired-bootstrap CI with lower bound > 0 **and** fix:break
   ≥ 2. This is the better-powered population; the clean 394 alone cannot separate rows that differ by 0.002.
2. **Clean confirmation** (n=394). The point estimate must stay positive, the CI lower bound must be ≥ −0.001, and
   fix:break must be ≥ 2. The −0.001 tolerance is the disclosed price of n=394 (±0.011 CI width); it is what makes
   `[0.5, 1.0]` a borderline GO rather than a NO-GO on a −0.0004 lower bound.
3. **Mechanism gate.** The increment over the row below it must be positive on molecules outside the train fold. This
   is what actually kills `[0.5, 1.25]`: see §4, where the 1.0 → 1.25 step is +0.0113 on train and −0.0002 on clean.

Everything below is `InChIKey-14` matching against `ext/massspecgym/MassSpecGym.tsv` (231,104 rows, 28,929 unique
keys; folds train 194,119 / val 19,429 / test 17,556 — the same file and the same check as `glsim_patch.md §A`).
**Leak status: no NIST data, no competition labels.** The bench truths are public library annotations (MoNA, MassBank,
RIKEN, GNPS, MS-DIAL, Enveda NP examples); the leak being measured is into GLACIER's *training set*.

---

## 1. How much of the bench is inside MassSpecGym (step 1)

The bench is the `p514_bench5.py` population rebuilt row-for-row from `p514_bench2.build(25)` — same sort, same
truth index, same candidate window. Reproduction check: the ALL row below re-derives 5a exactly (0.5882 / 0.6012 /
0.6100 / 0.6163 / 0.6238), so the rows are the same rows.

| truth status | molecules | share |
|---|---|---|
| in MassSpecGym, **train** fold (GLACIER was trained on the structure) | **846** | **61.0 %** |
| in MassSpecGym, val fold only | 81 | 5.8 % |
| in MassSpecGym, test fold only | 66 | 4.8 % |
| **not in MassSpecGym at all** (clean) | **394** | **28.4 %** |
| total | 1,387 | |

Rivals are much cleaner than truths — the contamination is concentrated on the answers, which is exactly the channel
that matters:

| rival status | candidates | share of 31,583 |
|---|---|---|
| in MassSpecGym (any fold) | 2,489 | 7.9 % |
| in MassSpecGym **train** | 2,338 | 7.4 % |

610 of the 1,387 molecules have *every* rival outside MassSpecGym; 218 are clean on both sides (truth and all rivals
out).

Composition (not a confound-free control, but worth knowing): the clean 394 are spread over GNPS 20 %, MS-DIAL 20 %,
MassBank 19 %, RIKEN 19 %, MoNA 18 %, Enveda-NP 3.6 % — Enveda NP examples are 22.3 % of the MSG-train group and are
almost entirely absent from the clean group by construction.

---

## 2. The 5a table, re-run on the clean subset (step 2)

Same rows, same `gl_fuse.rerank_multi(..., top_n=n, min_covered=2)`, inverse base. ΔMRR is always against the kz rule
**on the same subset**, so the "same rows" requirement is met molecule-for-molecule.

| λ pair | ALL, n=1,387 | MSG-train, n=846 | **CLEAN, n=394** | ΔMRR clean ÷ ΔMRR train |
|---|---|---|---|---|
| kz `[0.5, 0.5]` | 0.5882 | 0.6397 | 0.4292 | — |
| `[0.65, 0.65]` | 0.6012 (+0.0130) | 0.6562 (+0.0164) | 0.4327 (**+0.0036**) | 0.22 |
| `[0.5, 0.85]` | 0.6100 (+0.0218) | 0.6690 (+0.0292) | 0.4377 (**+0.0085**) | 0.29 |
| `[0.5, 1.0]` | 0.6163 (+0.0281) | 0.6777 (+0.0379) | 0.4394 (**+0.0102**) | 0.27 |
| `[0.5, 1.25]` | 0.6238 (+0.0356) | 0.6890 (+0.0493) | 0.4392 (**+0.0100**) | 0.20 |
| `[0.5, 1.5]` | 0.6249 (+0.0368) | 0.6902 (+0.0504) | 0.4399 (**+0.0108**) | 0.21 |
| `[0.35, 0.65]` | 0.5945 (+0.0064) | 0.6510 (+0.0113) | 0.4274 (**−0.0017**) | −0.15 |

Two facts from this table:

1. **The effect is ~3.4–5× larger on memorised molecules.** 84 % of the headline `[0.5, 1.25]` gain (+0.0356) comes
   from the 61 % of molecules whose truth GLACIER trained on: 0.0493 × 846/1387 = +0.0301 vs 0.0143 × 541/1387 =
   +0.0056 from everyone else.
2. **The ordering changes.** On train the gain rises monotonically with `lam_gl` (0.0379 → 0.0493 → 0.0504 for 1.0 /
   1.25 / 1.5); on clean it plateaus at 1.0 (0.0102 → 0.0100 → 0.0108) while the break rate climbs
   (6 → 8 → 10 rank-1 breaks). The `[0.5, 1.25]` recommendation is the train-ordering, not a clean one.

Better-powered **primary** population used by gate 1 (n=541: clean + MSG val/test, i.e. truth not in the train fold) agrees on the sign
but passes `[0.5, 1.25]` narrowly: +0.0076 `[0.65]` (CI −0.0001…+0.0158), +0.0103 `[0.5, 0.85]` (+0.0024…+0.0187),
+0.0128 `[0.5, 1.0]` (+0.0030…+0.0231), +0.0143 `[0.5, 1.25]` (+0.0028…+0.0260), −0.0013 `[0.35, 0.65]`.

---

## 3. The safety ratio in 5a is a train-set artefact

5a quotes `[0.5, 1.25]` as "+156 fixed / −25 broken, 6.2:1". Two corrections, both material:

- **The convention.** Those counts are against the *pop* base ranker (`p514_bench2.py`: "fixed" = truth becomes rank 1
  having not been pop-rank-1), not against the rule you ship. Against kz the same row is **+106 / −22 = 4.8:1**.
- **The population.** On the clean subset `[0.5, 1.25]` is **+15 / −8 = 1.9:1** (pop-base: +19/−9 = 2.1:1) versus
  **7.5:1** on MSG-train. The "safe 6:1 override" is not a property of the mechanism; it is a property of the molecules
  GLACIER memorised.

Rank-1 fixes per 100 molecules that still have headroom make the same point without the convention question:

| λ pair | train | clean |
|---|---|---|
| `[0.5, 0.85]` | 10.9 | 2.9 |
| `[0.5, 1.0]` | 14.6 | 4.3 |
| `[0.5, 1.25]` | 20.3 | 5.4 |

---

## 4. The mechanism test: the part of the sweep above `lam_gl = 1.0` is pure leak

If the "single-model override" (λ_gl > 1 lets GLACIER outvote the ranker) were a real mechanism, it would also work on
molecules GLACIER has never seen. It does not. Going `[0.5, 1.0] → [0.5, 1.25]`:

| population | improved | worsened | ΔMRR |
|---|---|---|---|
| MSG-train, n=846 | 37 | 20 | **+0.0113** |
| MSG val/test, n=147 | 5 | 4 | +0.0059 |
| **clean, n=394** | **8** | **13** | **−0.0002** |
| (not-train, n=541) | 13 | 17 | +0.0015 |

92 % of that increment (0.0069 of 0.0075) comes from the train molecules. Going on to `[0.5, 1.5]` behaves the same
way: +0.0125 on train, +0.0006 on clean, with clean improvements and breakages exactly balanced (15 / 17).

So the decision is not "is the lambda sweep leaky at all" — it is that **the sweep decomposes into one clean component
and one leaky component**:

- `[0.5, 0.85]` / `[0.5, 1.0]`: mostly re-weighting, survives at ~30 % of its apparent size (+0.0085 / +0.0102 on
  clean, CI lower bounds at or just under 0).
- anything beyond `lam_gl = 1.0`: the override, worth ~0 on clean molecules, and it is what buys the headline number.

---

## 5. Caveats, and what would change the verdict

1. **n is small.** 394 clean molecules, 305 rankable (225 of the 1,387 truths sit outside the 25-candidate window and
   can never move). The clean CIs are ±0.011 wide; `[0.5, 0.85]`, `[0.5, 1.0]` and `[0.5, 1.25]` are statistically
   indistinguishable *from each other*. The discrimination comes from gates 1–3 (§2 bootstrap, §4 mechanism), not from
   the point estimates.
2. **Difficulty confound, checked.** Clean molecules are intrinsically harder here (base MRR 0.429 vs 0.640 on train,
   0.717 on val/test). That could shrink deltas, so it was tested: val/test has the *highest* base MRR and a *smaller*
   λ effect than train, so "easier ⇒ bigger effect" does not explain the gap; and §4's 1.0→1.25 comparison is within
   the same molecules, so it is immune to the level difference.
3. **Structure-level test only.** This measures whether the truth's *structure* is in MSG. Since MSG aggregates GNPS,
   MoNA and MassBank, a query spectrum that appears in the bench may also be one of the MSG rows GLACIER trained on —
   that would be a stronger leak than measured. Treat these numbers as a lower bound on the leak.
4. **Proxy components.** The candidate list is the PubChem tier by `pop`, and the ICE side is a MetFrag-lite stand-in
   (`p514_diff.md §5a`). The ICE-heavy row `[0.35, 0.65]` should not be read as a verdict on real ICEBERG.
5. **Fold semantics.** The test uses MSG's `fold` column as the training split, as `glsim_patch.md §A` did. If GLACIER
   actually trained on `msg_all` (as the checkpoint provenance work concluded), the train/val split here is still the
   best available marker, but val/test molecules may also have been seen during model selection.

---

## 6. Recommendation

- Ship `[0.5, 1.0]` if you want the larger point estimate on clean data, `[0.5, 0.85]` if you want the tighter CI.
  They are the same trade within noise; both are 2.6–3.6× smaller than the bench claims.
- **Do not ship `[0.5, 1.25]`** on the strength of 5a. Its advantage over `[0.5, 1.0]` is +0.0075 overall, of which
  +0.0069 is molecules GLACIER trained on and −0.0002 is everything else. It also roughly doubles the rank-1 break
  rate on clean molecules.
- Expect the real gain of any λ change to be ~0.010 MRR on molecules GLACIER has not memorised, not ~0.036. On the
  leaderboard that is a much smaller effect than the bench implied.

---

## 7. Files

| file | what |
|---|---|
| `analysis/deepseek/lamleak_build.py` → `work/lamleak/bench.json` | rebuilds the 1,387 bench molecules, adds truth/rival InChIKey-14 + MSG fold tags |
| `analysis/deepseek/lamleak_run.py` → `work/lamleak/runs.txt`, `runs.json` | first pass: the 5a rows on ALL / clean / train / val-test / strict-clean |
| `analysis/deepseek/lamleak_run2.py` → `work/lamleak/run2.txt`, `run2.json` | decisive pass: NOT_TRAIN population, 10k bootstrap CIs, fix/break per headroom, mechanism test |
| `analysis/deepseek/lamleak_reconcile.py` → `work/lamleak/reconcile.txt` | explains 5a's +156/−25 (pop-base convention) vs the kz-relative +106/−22 |
| `analysis/deepseek/lamleak_comp.py` → `work/lamleak/comp.txt` | source-library composition of each subset |
| `analysis/deepseek/lamleak_msg.py` | fold/InChIKey summary of MassSpecGym.tsv |
| `analysis/deepseek/lamleak_side.py` → `work/lamleak/side.txt` | strict-clean count (218), Enveda share of train vs clean (22.3 % / 3.6 %) |

---

## 8. Ten-line summary

1. **Verdict: leaky.** 846 of 1,387 bench truths (61.0 %) are in MassSpecGym's train fold; 993 (71.6 %) are in MSG at
   all; only 394 are clean. Rivals are only 7.9 % in MSG, so the contamination sits on the answers.
2. The 5a lambda gain shrinks 2.6–3.6× on the clean subset: `[0.5, 1.25]` is +0.0356 overall but +0.0100 clean.
3. Clean-subset GO/NO-GO: `[0.5, 0.85]` **GO**, `[0.5, 1.0]` **GO**, `[0.65, 0.65]` NO-GO, `[0.5, 1.25]` NO-GO,
   `[0.35, 0.65]` NO-GO.
4. 84 % of the `[0.5, 1.25]` headline comes from the MSG-train molecules; the clean share is +0.0056 of +0.0356.
5. The mechanism test is decisive: `1.0 → 1.25` is +0.0113 on train and **−0.0002** on clean (8 improved / 13 worsened).
6. 92 % of that increment is train molecules. Everything above `lam_gl = 1.0` is the memorisation channel.
7. 5a's "6.2:1 fixed/broken" is vs the pop base, not the shipped rule; vs kz it is 4.8:1 overall and **1.9:1 clean**.
8. CIs (n=394, 305 rankable) are ±0.011, so `[0.5, 0.85]` ≈ `[0.5, 1.0]` ≈ `[0.5, 1.25]` on point estimate; the
   mechanism test, not the point estimate, breaks the tie.
9. Structure-level test only — if the query spectra themselves are MSG rows, the real leak is larger than measured.
10. Recommendation: ship `[0.5, 0.85]` or `[0.5, 1.0]`; drop the override; expect ~+0.010 MRR, not ~+0.036.
