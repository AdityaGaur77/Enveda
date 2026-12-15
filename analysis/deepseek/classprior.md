# CLASS PRIOR — spectrum→compound-class, added to the candidate score

**Verdict: NO-GO.** Measured, leak-free, on 2,932 hardbench molecules: the best clean-baseline
gain from a light spectrum→class classifier is **+0.0006 MRR [95 % CI −0.0021, +0.0034]**
(`frag_def`, λ 0.10, 22 rank-1 fixes / 20 breaks). The only channel whose CI excludes zero is the
weakest baseline (popularity, **+0.0035 [+0.0001, +0.0070]**), still below the +0.008 tie band and
on a baseline far weaker than the shipped ranker. On the pipeline-like ranker (`rr8`) the prior is
**−0.0002**. No patch is proposed.

## 0. Is the idea already closed?
Not in this form. `HANDOFF.md` has no CANOPUS and no spectrum→class classifier. The nearest
closed items are different mechanisms:
- **TNPF** (2026-11-24, `p510-tnpf` = **0.503 vs p510 0.503**, "TNPF flat: CLOSED") is a
  *transductive class mix*: it compares the `np_pathway` mix of the hidden rank-1 answers with
  the ranks 2-25 mix, never looks at the query spectrum, and only covers structures present in
  `natural_products.parquet`.
- **Cooccur/chemotaxonomy** (2026-11-08, "NO joint chemotaxonomy signal", all gain = the
  already-failed "has a LOTUS link" prior) is organism co-occurrence, not spectra.
- `research/ideas_20261108/NOTES.md` lists "class consistency" as an untested idea.

So the per-candidate term `log P(class(c) | query spectrum)` is genuinely untried, and it is the
only version that can fire on non-LOTUS candidates. Tested and closed here.

## 1. Instruments and leak protocol
- `work/hardbench/bench_hard.parquet`: 2,932 molecules, 123,304 candidate rows (≤60-row windows,
  truth always kept), candidate SMILES + truth flag + the clean scorers `frag_def` (MetFrag-lite)
  and `pop`, plus `rr8/nn/nn_ctrl/eng` for reference. `work/hardbench/bench_hard_spectra.parquet`:
  the query spectra.
- Classifier training: `data/train.parquet`, one spectrum per InChIKey-14, **all 2,932 hardbench
  IK14 groups excluded** (21,418 training structures). The class labels are rule-based RDKit
  classes (peptide / carbohydrate / flavonoid / alkaloid / terpenoid / polyketide / lipid /
  phenylpropanoid / other; `cp_classes.py`), so the prior sees no bench structure or spectrum.
- No GLACIER/ICEBERG and no NIST anywhere in this chain. The leak-inflated baselines (`rr8`, `nn`,
  `eng`) are reported only for contrast; the verdict uses `frag_def` and `pop`.

## 2. Ceiling: class *is* discriminative in a same-mass window
On the 2,802 windows with ≥3 candidates, windows average **3.47 classes**, the truth's class holds
**52 %** of the window on average, and the window's most frequent class is the truth's class in
**62 %** of molecules. An oracle that knows the truth's class and hard-filters to it (all 2,932
molecules):

| baseline | MRR@25 | oracle MRR@25 | Δ | top-1 | fixes | breaks |
|---|---:|---:|---:|---:|---:|---:|
| `frag_def` (clean) | 0.5606 | 0.6320 | **+0.0714** | 0.427 → 0.497 | 203 | 0 |
| `pop` (clean) | 0.3571 | 0.4800 | +0.1229 | 0.223 → 0.330 | 313 | 0 |
| `rr8` (leak-inflated, pipeline-like) | 0.5959 | 0.6544 | +0.0585 | 0.464 → 0.522 | 171 | 0 |

The headroom is real, so the question is entirely whether a *light* classifier can supply the
class. It cannot.

## 3. The light classifier
Binned peaks (1 Da) + neutral losses (1 Da) + peak-count, multinomial logistic (SGD), 9 classes.

| metric | value |
|---|---|
| in-distribution 3-fold group-CV accuracy (train) | 0.42 / 0.49 / 0.48 (majority class 0.43) |
| bench accuracy (leak-free) | **0.406** (majority 0.332), top-2 0.674 |
| per-class recall on bench | alkaloid 0.84, other 0.44, polyketide 0.40, **peptide 0.08, carbohydrate 0.13, flavonoid 0.04, terpenoid 0.10** |
| within-window pairwise `P(p_truth > p_rival)` | **0.278** (0.5 = no signal) |
| truth-class posterior rank inside its window | top-1 0.507, top-2 0.807 |

The model is essentially an N-containing detector: every N-heterocycle is called alkaloid and the
class-specific MS2 markers (sugar losses, immonium ions, isoprene losses) are not learned at this
feature/model strength. Within a window it is *anti-informative*: rivals are assigned higher
class probability than the truth.

## 4. Effect on ranking (score = z(base) + λ·log p̂(class))
λ tuned on a hash half, evaluated on the other half; 95 % CI over 2,000 bootstrap resamples of all
2,932 molecules:

| baseline | λ | ΔMRR@25 | 95 % CI | rank-1 fixes / breaks |
|---|---:|---:|---|---:|
| `frag_def` | 0.10 | **+0.0006** | −0.0021 … +0.0034 | 22 / 20 |
| `frag_def` | 0.20 | +0.0001 | −0.0038 … +0.0038 | 39 / 37 |
| `pop` | 0.40 | +0.0035 | +0.0001 … +0.0070 | 34 / 24 |
| `nn_ctrl` | 0.10 | +0.0011 | −0.0017 … +0.0038 | 23 / 22 |
| `rr8` | 0.05 | −0.0002 | −0.0019 … +0.0015 | 7 / 9 |

Recall@25 moves by +0.003 at most (`frag_def` 0.930 → 0.934). Variants do not rescue it:
- **Temperature + transductive prior correction** (`p^T · (f_cand/f_train)^b`, best on tune half):
  +0.0016 (`frag_def`), +0.0013 (`rr8`), +0.0065 (`pop`) — all at or below noise.
- **Transductive class mix alone** (the TNPF mechanism, recomputed here): −0.0012 … −0.0044,
  reproducing the board's flat 0.503.
- **Prior residual only** (`log p − log p_train`, removing global class bias): +0.0012 … +0.0024.

## 5. Why it fails, and what accuracy would be needed
Simulation on the same windows: a classifier that is right with per-molecule probability q
(otherwise a random rival class) and a calibrated softmax posterior:

| q | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 1.0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ΔMRR (`frag_def`) | −0.0121 | −0.0048 | +0.0023 | **+0.0091** | +0.0157 | +0.0227 | +0.0366 |

The measured classifier sits at q ≈ 0.45–0.50 (bench top-1 0.41, within-window top-1 0.51,
pairwise 0.28), which is exactly the ~0 measured delta. **Clearing +0.008 needs q ≥ 0.60,
+0.015 needs q ≈ 0.70.** The in-distribution CV says the light model cannot exceed the majority
class rate, and the rule taxonomy itself is the second bottleneck (4 of 9 classes have recall
≤ 0.13). A deep spectrum encoder with a clean taxonomy might reach q 0.6, but that is neither
"light" nor evidenced here, and scaling q = 0.6 by the oracle-ceiling ratio (0.0585 / 0.0714)
puts it at ≈ +0.007 on `rr8` — still below the tie band.

## 6. Board context (2026-12-03)
Current ties are at 0.514 and the tie band is ±0.008. A channel measured at +0.001 (clean) to
+0.0035 (weak baseline only) is 2–8× below the smallest detectable effect; the new 12-03 rows
(ICE/GL weight, vt2, NLC, parent512, prior 1/(i+2)) do not change that arithmetic.

## 7. What would change the verdict
1. A classifier whose *within-window* top-1 is ≥ 0.60 measured on hardbench (not global
   accuracy — the metric is the pairwise win rate inside the candidate window).
2. Labels that are internally consistent and spectrum-recoverable: LOTUS/NPClassifier
   `pathway`/`superclass` labels on the ~275 k structures (offline `natural_products.parquet`)
   instead of RDKit rules, with the group split kept.
3. Evidence that the deployed score is class-blind; `frag_def` already contains hexose/CO₂/H₂O
   loss terms, so most of the class signal is probably already priced in.

## 8. Reproduce
```
py -3.14 -X utf8 analysis/deepseek/cp_classes.py   # rules + window class anatomy
py -3.14 -X utf8 analysis/deepseek/cp_oracle.py    # oracle ceiling per baseline
py -3.14 -X utf8 analysis/deepseek/cp_train.py     # leak-free classifier + bench posteriors
py -3.14 -X utf8 analysis/deepseek/cp_cv.py        # in-distribution group CV
py -3.14 -X utf8 analysis/deepseek/cp_rank.py      # λ sweep, tune/eval split
py -3.14 -X utf8 analysis/deepseek/cp_residual.py  # spectrum term vs transductive mix
py -3.14 -X utf8 analysis/deepseek/cp_recal.py     # temperature + prior correction
py -3.14 -X utf8 analysis/deepseek/cp_final.py     # bootstrap CIs + accuracy→gain simulation
```
Artefacts in `analysis/deepseek/work/cp_*` (`cp_hardbench_cls.parquet`,
`cp_clf_posterior.parquet`, `cp_final.json`, `cp_residual.csv`, `cp_recal.csv`).

Caveats: hardbench truths are competition-train structures, so `rr8/nn/eng` are leak-inflated;
the verdict rests on `frag_def`/`pop`, which are truth-free. The bench windows are capped at ≈60
rows, so the deployed 14 k-row PubChem tier would give more class diversity (a *larger* ceiling)
but the same classifier-accuracy wall. LightGBM was tried and crashes on this host
(`0xC0000409`), so the linear model is the strongest "light" model actually measured.
