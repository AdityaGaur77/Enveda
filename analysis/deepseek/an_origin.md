# AN-ORIGIN — neighbourhood of the molecules Enveda bought

## Defaults rejected

**Verdict: NO-GO.** No pre-registered arm clears the deployment gate. The shipped merged MRR@25 is **0.22899**. The largest warm point estimate is `warm_product_density_cut`: **0.21699**, Δ **-0.01200 [-0.02825, +0.00317]** against the shipped five slots. No notebook cell is proposed.

- **Source classifier:** rejected. A fitted `enveda-180` probability would mix source membership with the closed class prior; this experiment measures exact distance to the actual source keys.
- **NP-likeness relabelled as origin:** rejected. The NP arm in `work/an_np/results.json` is a separate fragment-score intervention; origin here is a 182,941-key neighbourhood and their association is measured.
- **Bench-tuned blend / learned reranker:** rejected. The only combinations are direct product and equal rank-sum, with no weight, exponent, threshold, or class fitted on these 100 answers.

## Frozen instrument and leak protocol

| item | implementation |
|---|---|
| bench | the same 100 `big_depth` timsTOF class-3 truths and full ±10 ppm PubChem rows as `an_cold.md` / `an_var.md`; 90 truths are outside the model's raw top 25 |
| analogue baseline | deployed `[M+H]+`/`[M-H]-` anchors, five max-weighted votes with `modcos⁴`, positions 2/4/6/8/10; warm anchors 426 rows covering 89/100, cold anchors 226 covering 68/100 |
| origin reference | 1,153,785 `enveda-180` train rows → **182,941 unique valid IK14**; 0 keys have conflicting SMILES and 0 fail RDKit |
| structure representation | RDKit Morgan radius=2 fpSize=2048; stereochemistry removed; the same representation as the shipped analogue; median 46 on-bits/reference |
| salt check | 0.0% of reference SMILES contain `.`; normalisation has already removed salt components |
| origin scores | exact maximum and zero-filled mean of the five largest Tanimotos; references sharing no bit have T=0 and need not be visited |
| exclusions | uncut removes the query's raw and canonical `sanpier` key; cut additionally removes every reference at Tanimoto ≥0.95 to the truth |
| metric | ordinary MRR@25 (`1/r`, zero above 25), paired query bootstrap, 4,000 draws, seed 23; the old `1/(2r)` values are retained only for reconciliation |

The sparse index is exact, not LSH. A smoke test on one real 18,488-row window compared its top-five answers with RDKit for **2,195,292 candidate–reference pairs; maximum absolute error was 0**. The baseline also reproduces the frozen pure/exact legacy MRR values **0.2184166667 / 0.1066666667** and the model's full-tier MRR@25 **0.0301571852** to machine precision.

Across the 100 queries, the own-key guard finds **100** raw/canonical reference entries and the truth fingerprints have **100** unit-Tanimoto reference entries. The 0.95 cut removes **0 additional references in 0/100 queries**. Uncut remains the optimistic / deployment-like sensitivity; cut is the conservative falsification and cannot itself be deployed because it uses the bench truth to censor references.

## (1) Truth rank in the full tier

Ranks use the frozen raw-PubChem-IK14 dedupe. `Absent` is the 90-query subset outside the model's raw top 25. Δ is paired against the shipped warm analogue's pure tier rank, not against the model.

| arm | median | top-5 | top-25 | MRR@25 | absent median | absent MRR@25 | Δ pure vs analogue [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|
| shipped analogue | 2 | 0.59 | 0.69 | 0.44675 | 2 | 0.45662 | — |
| origin max, cut | 1566.5 | 0.01 | 0.02 | 0.00553 | 1630 | 0.00614 | -0.44122 [-0.52396, -0.35736] |
| origin 5-NN density, cut | 2068.5 | 0.00 | 0.03 | 0.00240 | 2134.5 | 0.00267 | -0.44435 [-0.52777, -0.36032] |
| binary source membership, cut (diagnostic) | 5030 | 0.00 | 0.00 | 0.00000 | 5030 | 0.00000 | -0.44675 [-0.53101, -0.36286] |
| origin max, uncut | 1566.5 | 0.01 | 0.02 | 0.00553 | 1630 | 0.00614 | -0.44122 [-0.52396, -0.35736] |
| origin 5-NN density, uncut | 2068.5 | 0.00 | 0.03 | 0.00240 | 2134.5 | 0.00267 | -0.44435 [-0.52777, -0.36032] |
| binary source membership, uncut | 5030 | 0.00 | 0.00 | 0.00000 | 5030 | 0.00000 | -0.44675 [-0.53101, -0.36286] |

## (2) Five analogue slots: merged MRR@25

Product is literally `analogue × origin`; zero origin therefore vetoes rather than shrinks a vote. Rank-sum uses average ranks for ties among distinct IK14 values and gives both channels equal weight. No epsilon, min–max scaling, or fitted calibration is added. Δ is against the shipped arm on the same 100 merged lists.

| origin references | combination | pure MRR@25 | merged MRR@25 | Δ merged [95% CI] | better / worse | merged top-25 |
|---|---|---:|---:|---:|---:|---:|
| — | **shipped analogue** | 0.44675 | **0.22899** | — | — | 0.62 |
| cut | product max | 0.36685 | 0.19440 | -0.03458 [-0.06134, -0.01108] | 5 / 22 | 0.52 |
| cut | product 5-NN density | 0.41683 | 0.21699 | -0.01200 [-0.02825, +0.00317] | 6 / 14 | 0.57 |
| cut | ranksum max | 0.08710 | 0.06507 | -0.16392 [-0.20409, -0.12417] | 2 / 50 | 0.21 |
| cut | ranksum 5-NN density | 0.06731 | 0.05932 | -0.16967 [-0.20900, -0.12875] | 2 / 49 | 0.17 |
| uncut | product max | 0.36685 | 0.19440 | -0.03458 [-0.06134, -0.01108] | 5 / 22 | 0.52 |
| uncut | product 5-NN density | 0.41683 | 0.21699 | -0.01200 [-0.02825, +0.00317] | 6 / 14 | 0.57 |
| uncut | ranksum max | 0.08710 | 0.06507 | -0.16392 [-0.20409, -0.12417] | 2 / 50 | 0.21 |
| uncut | ranksum 5-NN density | 0.06731 | 0.05932 | -0.16967 [-0.20900, -0.12875] | 2 / 49 | 0.17 |

The failure is specificity, not an empty source neighbourhood. The truth's median max Tanimoto is **0.580** and its median five-neighbour mean is **0.510**, yet max similarity puts only 1/100 truths in the tier top five. Other same-mass rows have equally plausible Enveda neighbourhoods. The binary membership control puts 0/100 in the top 25. Every cut/uncut pair is identical, so none of the negative result is caused by the 0.95 cleaning rule and none of the uncut signal is a near-duplicate dividend.

The least-bad warm intervention is product density: 6 queries improve and 14 worsen. Its CI crosses zero but the point estimate is below the shipped arm and below the +0.008 GO threshold; cold is negative too. Product max significantly hurts, and both rank-sum arms lose most of the analogue rescue rather than adding an independent origin ordering.

### Cold analogue retrieval

Cold removes `enveda-180` only from the **spectral-anchor retrieval**; the origin reference remains `enveda-180` by definition. This is a complementarity stress test, not a source-free origin score.

The cold shipped baseline is **0.09282** merged MRR@25.

| arm | cold merged MRR@25 | Δ vs cold shipped [95% CI] |
|---|---:|---:|
| product max, cut | 0.08432 | -0.00850 [-0.02342, +0.00458] |
| product density, cut | 0.08807 | -0.00475 [-0.01167, +0.00025] |
| ranksum max, cut | 0.03990 | -0.05292 [-0.08400, -0.02417] |
| ranksum density, cut | 0.03865 | -0.05417 [-0.08717, -0.02317] |
| product max, uncut | 0.08432 | -0.00850 [-0.02342, +0.00458] |
| product density, uncut | 0.08807 | -0.00475 [-0.01167, +0.00025] |
| ranksum max, uncut | 0.03990 | -0.05292 [-0.08400, -0.02417] |
| ranksum density, uncut | 0.03865 | -0.05417 [-0.08717, -0.02317] |

## Reverse test: rows already in the model's 25

This sort adds no candidates and cannot affect the 90 absent truths. `Promote` sorts high origin first; `reverse` sorts low origin first. The in-base CI uses only the 10 queries for which either ordering can change reciprocal rank.

| ordering | all-query MRR@25 | Δ all [95% CI] | in-base MRR@25 (n=10) | Δ in-base [95% CI] |
|---|---:|---:|---:|---:|
| shipped model order | 0.03016 | — | 0.30157 | — |
| promote max, cut | 0.02011 | -0.01004 [-0.03705, +0.01144] | 0.20114 | -0.10043 [-0.34364, +0.11669] |
| promote density, cut | 0.01468 | -0.01548 [-0.04406, +0.00579] | 0.14676 | -0.15481 [-0.39304, +0.06157] |
| reverse max, cut | 0.00655 | -0.02361 [-0.05461, -0.00046] | 0.06549 | -0.23609 [-0.48080, -0.02377] |
| reverse density, cut | 0.00753 | -0.02262 [-0.05344, -0.00012] | 0.07533 | -0.22624 [-0.47510, -0.01416] |

Both directions lose to the model order. High-origin-first is less damaging than low-origin-first, so the neighbourhood is not actively perverse, but neither direction preserves the truths already found. This rejects using origin as a stand-alone list reranker as well as using it to choose the five inserts.

## Not the class prior, not NP-likeness

`classprior.md` trains a spectrum→nine-class classifier and adds `log P(class|spectrum)`; its best clean result is +0.0006 MRR [−0.0021,+0.0034] on a different hardbench. No class labels, class probabilities, or spectral class model enter AN-ORIGIN. The NP experiment uses RDKit Contrib NP_Score, a general natural-product-versus-synthetic fragment model. Its selected α=0.125 changes this same shipped merge by **+0.00883 [−0.00150,+0.02075]** warm and **−0.00542 [−0.01392,0]** cold. Those are different mechanisms and different per-candidate inputs.

Within each full tier, the following Spearman correlations measure whether origin merely restates NP score. They are diagnostics only and did not select an arm.

| origin score | median Spearman with NP_Score | interquartile range |
|---|---:|---:|
| max_cut | -0.513 | -0.557 … -0.445 |
| density_cut | -0.522 | -0.569 … -0.454 |
| max_uncut | -0.513 | -0.557 … -0.445 |
| density_uncut | -0.522 | -0.569 … -0.454 |

Plain membership is also measured separately: a mean **1.00%** of valid tier rows have an uncut unit-Tanimoto source match (1.00% after the truth-near cut). Its pure rank appears above, showing whether the binary flag alone reproduces the pure-tier result. E180X is likewise not a duplicate of this experiment: `r1map.md` shows a binary source-flag partition inside an existing list, with no full-tier Tanimoto density. `series.md` uses test–test spectral neighbours, not this source reference set.

## Choice checks

| choice | could it travel / is it the usual first move? | why it fits this project |
|---|---|---|
| exact sparse inverted index | The technique is generic; brute-force all-pairs or approximate LSH is the usual shortcut. | About 1.4 million tier rows meet 182,941 references here; exact sparse counts make the requested measurement feasible and the RDKit smoke test removes approximation doubt. |
| zero-filled 5-NN mean | k-NN is common, but k is not tuned on the answers. | Five references match the five shipped analogue slots; zero filling prevents a candidate with one neighbour from winning on a favourable mean. |
| raw + canonical own-key guard and separate 0.95 cut | De-duplication is standard; this bench has raw keys that differ from sanpier canonical keys. | It preserves `an_var.md` ranks while making the requested near-duplicate sensitivity explicit rather than hiding aliases. |
| direct product / equal rank-sum | Both are common fusion defaults, but they are mandated measurements, not selected after a weight sweep. | They answer whether source neighbourhood adds information to the already strong spectral analogue without learning another 100-row ranker. |
| ordinary merged MRR@25 | The frozen reports also quote legacy `1/(2r)` slot arithmetic. | Ordinary reciprocal rank prices the actual 2/4/6/8/10 output positions; exact legacy reconciliation keeps the comparison anchored to the shipped cell. |

## Limits

- This is the established raw-IK14 tier bench and model-top-25 proxy, not an actual pipeline `submission.csv`; it supports a paired channel decision, not a board-point forecast.
- The bench is deliberately source-skewed (99/100 truths only in `enveda-180`, the other also there). All 100 raw query keys occur in the reference; no canonical sanpier alias does. That is the hypothesis being tested, but it prevents extrapolation to a verified source-different hidden stratum.
- The cut uses truth to remove references and is therefore an audit, not a shippable feature. A result that disappears after the cut is near-duplicate evidence.
- Cold changes spectral anchors, not the origin library. The origin score has no meaningful `enveda-180`-free cold form without changing the hypothesis.
- Exact origin scoring took 3619.3 s with 6 workers after a 240.3 s reference build; this cost is reported even though no runtime patch is proposed unless the verdict is GO.

## Reproduce

```bat
set PYTHONDONTWRITEBYTECODE=1
set NUMBA_NUM_THREADS=1
py -3.14 -X utf8 analysis/deepseek/an_origin.py build
py -3.14 -X utf8 analysis/deepseek/an_origin.py smoke
py -3.14 -X utf8 analysis/deepseek/an_origin_source_audit.py
py -3.14 -X utf8 analysis/deepseek/an_origin.py bench --workers 6
py -3.14 -X utf8 analysis/deepseek/an_origin.py summarize
py -3.14 -X utf8 analysis/deepseek/an_origin_report.py
py -3.14 -X utf8 analysis/deepseek/an_origin_validate.py
```

Artifacts: `an_origin_design.md` (pre-design defaults and decision rule), `an_origin.py`, `an_origin_source_audit.py`, `work/an_origin/source_audit.json`, `work/an_origin/{library.npz,library_smiles.parquet,build.json,bench.json,results.json,validation.json}`, and `work/an_origin_{build,smoke,pilot,bench}.log`. The NP control is `work/an_np/results.json`.

No Kaggle, web, NIST, push, or submission was used. All newly written project files are under `analysis/deepseek/`.
