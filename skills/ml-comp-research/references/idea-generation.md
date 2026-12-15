# Research and idea generation protocol

Built from evidence, not taste. In CASMI26: 233 submissions, 172 helper tasks, 361 reports. In BirdCLEF+ 2026: our
bronze plus the write-ups of places 1-5. The scoreboard of idea SOURCES:

| Idea source | Track record | Use |
|---|---|---|
| Past winners' released assets (weights, recipes) of this or a close competition | BirdCLEF: 4 of the top 5 started there; one jump 0.910 -> 0.928 | **Always, week 1** |
| Train or distill a strong model on the test domain | CASMI: our best private (0.379) was one GLACIER fine-tune. BirdCLEF: all top 5 distilled a foundation model | **Always, week 1-2** |
| Use the unlabeled test inputs (pseudo-labels, self-training) | BirdCLEF: all top 5. CASMI: never tried | **Always ask** |
| Ensemble members that make different errors | BirdCLEF: all top 5; equal weights held on private | Weeks 2+ |
| Rules from the error table (anatomy) | CASMI: the only December private gain (rank-2 swap, +0.009) | Weeks 2+ |
| Metadata priors (site, time, popularity) with shrinkage | BirdCLEF: small validated gains. CASMI: unshrunk popularity priors lost (-0.025 private) | Small, validated only |
| Copying a newer public notebook as the base | CASMI: +0.061 public, +0.006 private over 6 weeks | Parts only |
| Knob sweeps | 256 public one-knob arms: 6.3% won, max +0.009. Our 139 sub-2-flip tests: coin flip on private | **Last resort** |
| Literature / web deep-research rounds for "a breakthrough" | CASMI: many rounds; no winner came from them directly | Time-boxed, for assets and components |

## Step 1: research sweep (day 1, then once per phase; 2-3 hours, one page out)

Search in this order and stop when the page is full:
1. This competition's past editions: top-5 write-ups, released weights, inference notebooks.
2. Similar competitions (same data type or metric): top-5 write-ups. Search Kaggle "solution write-up <data type>".
3. This competition's forum: top-voted posts, "best single model" and "what helped" threads, data/metric quirks.
4. Top public notebooks: list their **components** (one line each), not their scores.
5. The domain's foundation models and benchmarks (papers, model hubs): what can be fine-tuned or distilled here?
6. Extra data allowed by the rules.

Output: `research/ASSETS.md`, one page: assets (weights, data, models) with licence and size; components seen; the
2-3 recipes the winners of close competitions share. Not a 300-line report.

## Step 2: find the headroom before the ideas

0. **Bottleneck hunt (the CASMI26 winner's method):** follow the information through the pipeline. Where is it
   thrown away? Signs: a ranker that only sees scalar scores, z-scoring unrelated engines together, a model that
   takes only the first formula, rules that override a model. Fix the lossiest step with a model that sees more.

1. **Oracle ceilings per stage** on validation: if candidate generation were perfect, if the ranker were perfect,
   if calibration were perfect. The stage with the biggest gap is where ideas go.
2. **Error table:** split the loss into buckets (absent / rank 2-5 / deep, per subgroup). Size each in flips.
3. **Separability check per bucket:** is there ANY available signal that separates truth from the wrong winner
   (AUC vs a shuffled-label control)? If not, no rule can fix that bucket: it needs new data or a new model.

## Step 3: generate ideas (a portfolio, not a list)

Every week, write at least one idea of each kind:
- **Model-level:** train, fine-tune, distill, self-train (sources 1-3 above).
- **Data-level:** new data, pseudo-labels, augmentation, external libraries.
- **Pipeline-level:** a rule, a prior, an ensemble member, from the error table.

For each: "the default here is X" (what everyone tries; use the antialgorithm skill if installed). Do not throw the
default away by reflex: proven recipes (past winners' weights, distillation) are defaults that WIN. Be original in
the anatomy-driven rules; be conventional in the model stack.

**Principle filter:** prefer an idea with a mechanism that makes sense over one that only scores. Hand rules
(shields, locks, swap margins, popularity or membership priors) are the overfitting path: in CASMI26 the teams built
on them fell to ~0.370 private while the winner, who banned them, reached 0.509.

Each idea is one line: `rule/model R fixes bucket B (size S flips) because C; falsified if F`.

## Step 4: size gate, then price

1. `scripts/idea_size.py` with the bucket size and a realistic fix rate. Oracle ceiling under 3 public flips -> drop.
   Expected under 2 flips after shrink -> do not spend a slot; merge it into a bigger change or drop it.
2. Price survivors with `scripts/price_idea.py` on validation (control, split halves, CI).
3. **Shrink bench gains by half** before deciding. In CASMI26, 24 bench GOs averaged +0.0003 on private.
4. Pre-mortem: write the most likely reason it fails on private. Run the cheapest test of that reason first.

## Step 5: helpers and humans

- Helpers do: research sweeps (step 1), oracle ceilings and error tables (step 2), separability checks, pricing,
  replication of a write-up, ablations. Ask for tables and numbers.
- Helpers do NOT pick ideas. If you ask a small model for "ideas", ask for 10, each with bucket, oracle size and a
  falsification test, then choose yourself.
- The human sees the error table and the portfolio each week. Big calls (switch base, start training) are theirs.

## Step 6: ledger and review

Keep `IDEA_LEDGER.md` (template in `templates/`). Every Sunday: which SOURCE produced the wins? Move effort there.
If 3 weeks pass with only pipeline-level ideas tested, the next slot goes to a model-level idea.
