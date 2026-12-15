# CASMI26 research master brief — 8 November 2026

## Purpose and scope

This is a shareable, evidence-first handoff for collaborators and other AI agents working on the Enveda CASMI26 molecule-identification project.  It records the project state, what was actually tested, what failed, what remains open, and why.  It supersedes informal chat summaries and should be read together with the live project ledger at `research/RESEARCH_LEDGER_2026-11-08.md` and `HANDOFF.md`.

**Important operating rule:** this is a research document, not an instruction to submit a notebook, use a dataset, or change code.  Treat every unreplicated idea as a hypothesis.  Do not alter project code or submit anything without the project owner's approval.

## Executive snapshot

| Item | Current evidence |
|---|---|
| Best recorded public score | **0.481**, `nn480-v2np` (submission 58122870); `nn480-v2k` tied it. |
| Previous stable reference | `nn480-v2` = 0.480. |
| Board context | At the last check, leading public scores were 0.537, 0.529, 0.525, 0.520, 0.504, 0.503. |
| Main bottleneck | Correct structures are broadly present in candidate sources, but lie deep in large same-mass/isomer windows.  The leverage is separating ranks 1–3, not adding generic candidates. |
| Competition reality | The public board is roughly 130 molecules, so tiny changes such as +0.001 are noise-scale.  They do **not** prove one additional rank-1 answer. |
| Strongest conclusion | Many apparently promising offline improvements have not transferred.  Future work needs a pre-registered, leakage-resistant evaluation and a material effect before an LB test. |

The task ranks up to 25 candidate structures for each molecule.  Evaluation canonicalizes tautomers and effectively evaluates the first InChIKey block (stereo-insensitive at that level).  Test spectra are timsTOF; there are no retention-time, CCS, or ion-mobility fields.  The challenge includes library-known molecules, database-known molecules lacking reference spectra, and genuinely novel/class-3 structures.  The host has said that many structures were not previously described, so a library-only solution cannot be sufficient.

## System as currently understood

- Training collection: about **2.54M spectra / 275,810 structures**.
- Base approach: assemble candidates from public chemical sources and analog/generation engines; score with neural spectrum models, structural/fragment evidence, popularity/NP priors, and conservative recovery logic.
- The current best neural ensemble is `nn480-v2`, which restores the scorer from `bgunshui/casmi26-scorer-v2-model`.  The original public source notebook disappeared, but this dataset model reproduces the 0.480 result.
- The physical fragment component already uses a strong MetFrag-lite configuration: mass tolerance 0.005, linear intensity weighting, hydrogen adjustment -2…+3.  It scores fragment masses largely independently across spectra and averages; it does not retain a joint energy-resolved fragmentation graph.
- The visible test has repeated observations: 345/400 molecules have at least two spectra, 248/400 have at least three.  279/400 have at least two distinct collision energies within one adduct; 118/400 have all 20/40/60 eV scans within one adduct.  The final best pipeline already consumes multiple spectra, although several possible cross-view consistency features are unused.

## Validation rules that prevent self-deception

1. **Public-LB deltas below about 0.01 are not decisive.**  A host discussion noted that full-list offline gains below about 0.03 are often invisible on this public panel; an estimated difference standard error is about 0.016 at ~130 molecules.
2. **Do not translate MRR change directly into a count of correct molecules.**  MRR can change through many rank movements, not only rank-1 flips.
3. **Do not use a simulation that leaks priors, candidate lists, or structures.**  Existing hardbench results are useful triage, not proof of an LB gain.
4. **Use scaffold/source splits and paired confidence intervals.**  For a new isomer discriminator, compare truth against the strongest same-formula rival—not a randomly easy decoy pool.
5. **Prespecify the gate.**  A candidate idea should have a defined target, ablations, and a stop condition before a Kaggle run.
6. **Check competition eligibility before using any external weights/data.**  In particular, NIST-derived material is prohibited by host discussion.  Non-commercial external-model terms need direct confirmation from the current host clarification, not an assumption.

## What was tested or audited

### Model, augmentation, and score fusion

| Idea / experiment | Evidence and result | Verdict |
|---|---|---|
| Synthetic GLACIER/fake-spectrum training | `bench_np`: neural top-1 / +pop control 0.206 / 0.401; synth-all 0.169 / 0.371; synth-A 0.173 / 0.392.  MRR control .660 vs synth .536/.523. | **Closed for this recipe.** Synthetic spectra degraded the neural scorer. |
| Fine-tuning with tims/ICEBERG material | `nn480-ice v2` 0.478 vs 0.480.  Fairer `p482-glA` comparison also hurt. | **Closed.** No evidence this fine-tuning transfers. |
| Extra self-trained/control neural scorer | `nn480-ctrl` 0.474; no visible gain from fusion. | **Closed as tested.** |
| SpecBridge representations | Small clean test sets (n=14/44); alone much worse than control, fusion generally -0.01 to -0.13; apparent best CI crosses zero. | **Closed.** |
| Public 0.482 notebook layers | Reproduced at 0.461 when layers were added to correct 0.480 base.  The loss comes from mass-prior/mass-rank rule, RR8 and LOTUS layers—not missing model weights. | **Do not adopt.** |
| NP score weight | NP_W 0.02 → 0.12 gave 0.481, a +.001 tie-scale effect.  Other knobs added nothing. | **Weak, unresolved direction only.** NP_W .20/.30 were pending at the time of this snapshot. |
| Single-score isotonic calibration | A monotone transform cannot change ordering of one fused score. | **Rejected mathematically.** |
| Top-1 gated arbitration | Existing best pipeline already has a five-shield fragment recheck. | **Not a new idea.** |

### Candidate recall, external spectra, and structure sources

| Idea / experiment | Evidence and result | Verdict |
|---|---|---|
| Add generic candidates / larger candidate caps | Exact mass/adduct failures are near zero; truth is in COCONUT/PubChem around 99%, but many same-mass windows exceed 60 structures.  Tail/slot changes estimated <=.003. | **Not the main lever.** Rank existing isomers first. |
| `stardjyeah/casmi26-extlib` GNPS/MassBank spectra | 2,086 usable new keys, only 191 NP.  89% of GNPS rows are near train duplicates with different isomer labels; 0/400 visible-test matches at cosine >=.7; loose false promotion 27%. | **Closed.** Net value <=.001, likely negative. |
| EnvedaDark library | No usable official public release was found. | **Not found, not proven absent.** |
| Metric-identity duplicate slots | Smoke audit: 12 complete lists / 300 slots, zero tautomer/stereo metric duplicates, zero unparsable entries. | **No evidence of slot waste.** Not a full 400-molecule audit. |
| Salt stripping | 0 of 275,810 train structures contain `.`. | **Closed.** |
| MARLIN de-novo model | Real public code exists; formula-free DreaMS→Morgan fingerprint→mass-shell diffusion.  Published NPLIB1 top-1 is 16.94%, top-10 23.54%; runtime roughly 34 sec/spectrum on L40S for 384 decodes.  Weights/data are CC-BY-NC; paper evaluation uses true mass and cannot be copied. | **Research-only, not a fast solution.** Verify eligibility and provenance first. |
| Other external generators | MetGenX uses NIST-trained embedding and is therefore unsuitable; FRIGID/FOAM/FlowMS/MS-GPT have weaker/conditional results or unclear licensing; GEMS code/weights unavailable. | **No clean drop-in breakthrough found.** |

### Ranking / chemical evidence

| Idea / experiment | Evidence and result | Verdict |
|---|---|---|
| Hardbench learned ranker | On 2,342 clean NP holdouts, baseline MRR .535, RR8 .596, whole-order LGBM .700.  Stronger baseline .578, RR8 .634, whole LGBM .718.  But swapping it into the restricted RR8 rail tied (+.003…+.006). | **Promising diagnostic, no deployment claim.** Needs full-pipeline/GLACIER evaluation. |
| Set-level chemotaxonomy / joint LOTUS co-occurrence | All apparent gain was a per-molecule LOTUS-link prior already known to fail on LB.  Joint signal minus prior -0.002 panel, -0.03…-.05 hardbench; even oracle taxa hurt. | **Closed.** |
| Negative-mode-only scoring | Negative MetFrag-lite/LGBM helps negative-only NP by +.05…+.07 MRR, but only 29/400 visible molecules lack positive spectra; estimated LB contribution ~.004.  Current pipeline already uses negative spectra in fragment check. | **Low-priority, not LB-tested.** |
| Fingerprint twins | 2048-bit Morgan r2 makes 174/2342 queries identical to a wrong same-formula rival (1,751 pairs).  Atom-pair counts distinguish all.  Yet 151/162 residuals are acyclic lipid isomers, and spectra favour the wrong twin 67 times vs truth 36.  Oracle ceiling +.010 MRR; realistic expected ~.001. | **Closed as a retraining target.** |
| Analog site-localization rerank | Fixed-list test, untouched folds n=1,807: site evidence C vs plain spectrum-retrieved analog B = +.0001, CI [-.006,+.006].  B vs strong baseline A +.021, but production already has an analog channel and bench lacks full GLACIER/RR8 pipeline. | **Site-localization rerank closed.** Better analog-parent ranking remains an untested pipeline question. |
| Test-set network rerank | An early easy panel improved 0.572→0.594; once joined simulation shards were used, all settings were flat/worse. | **Closed in its existing form.** |
| Collision-energy independent averaging | Prior per-CE/mean variants were neutral or worse (e.g. GLACIER each .7072 vs mean .7082; an LB CE-each experiment .441/.440 vs .445). | **Closed for independent CE fusion—not a proof against all energy-aware models.** |

### Newer high-risk pilots that are now also resolved

| Pilot | Evidence and result | Verdict |
|---|---|---|
| Energy-coupled fragmentation-path / fragment-flow rerank | 1,188 same-formula top-2 pairs with multi-CE spectra; 757 test pairs.  Path score dMRR 0.000, CI [-.004,+.004], against MetFrag-lite margin +.0006; energy-label shuffle loses nothing; when truth is rank 2, path favours it 42%. | **Closed for the implemented top-1-vs-top-2 path reranker.** |
| Cross-instrument transfer | 2,474 molecules with timsTOF plus another instrument; test 819 / 222 NP.  Library baseline MRR .881; best simple intensity transform +.009 CI [.001,.018] but NP nonsignificant.  Energy-aware/LGBM pair model learned an artefact; expected LB <=.001 because reach is only library class. | **Closed as a score-transfer route.** The analog-parent quality model is a separate lead. |

## Why the obvious "major ideas" have not paid off

The central recurring failure mode is that offline panels reward easy library-like retrieval, while the competition’s hard cases are close isomers and undescribed structures.  Broad changes—synthetic training, new external libraries, candidate expansion, global priors, and generic network propagation—either hurt on LB or only improve a proxy that is structurally unlike the hard test subset.  Conversely, a mechanism can be chemically interesting but still have almost no reach: cross-instrument transfer is limited to library matches; negative-mode-only gains touch very few public molecules; fingerprint twins are mostly fundamentally ambiguous lipid isomers.

This means the next genuine breakthrough has to be both (a) applicable to a nontrivial share of top-ranked ambiguous candidates and (b) able to prove it beats same-formula rivals under a realistic split.

## Generation / class-3 research

Existing generator rules include limited `derive(max_steps=2)`, CH2 homologs, halogen changes, SH/OH, acid/amide conversions, and newer chain-end homolog rules.

Realistic analog-parent reach (truth excluded) shows the limit:

| Parent/reaction setting | Reach |
|---|---|
| Old rules, 6 parents | 36% (32/88) |
| Old rules, 20 parents | 48% (42/88) |
| New rules, 6 parents | 40% (35/88) |
| New rules, 20 parents | 50% (44/88) |

Larger parent count helps more than the additional rule set, but broad generated injection hurt previous LB runs (a 20-parent attempt 0.473→0.463) and generated candidates contribute only about .015 in prior accounting.  Among 44 misses, only five have an oracle parent in the top 20; missed parents have median similarity .68 vs .81 for reachable cases.  Thirteen require a ring-count change.  The immediate bottleneck is often **parent retrieval**, not merely a missing transformation rule.

### Still-worthwhile generation hypothesis: curated graph-edit grammar

This is a secondary, genuinely different research direction—not a deployment recommendation:

1. Mine mass-balanced graph-edit templates from training structures or use a clearly licensed Rhea/RetroRules subset, implementing transformations locally with RDKit rather than copying restricted code.
2. Hold parent retrieval fixed to the existing six spectral analogs.
3. Generate at most two new products per query and require a measurable reach increase (for example, at least six additional successes among the 44/88 difficult cases) without more than doubling candidate count.
4. Only then test ranking.  Do not insert a broad generated tail.
5. A later extension could use reliable fragment atom masks to constrain or rank edits, but only after a fixed-list fragment discriminator works.

This is motivated by anchor-to-product transformation work such as BAM, but it is **not** a copied implementation and has a serious parent-retrieval risk.  Some published packages/data are non-commercial or unavailable, so provenance must be audited before use.

## Research ideas: status ordered by expected value

### A. Best remaining practical lead — better analog-parent ranking, then narrow generation

The cross-instrument pilot found that an LGBM using matched peaks and mass difference improved analog-parent Tanimoto by +.042; this was not an instrument-transfer win.  The site-localization experiment also showed plain analog similarity B beat a strong hardbench baseline by +.021, although that benchmark does not match the production rail.

**Next experiment:** evaluate improved spectrum-retrieved analog-parent selection inside a full pipeline-faithful candidate/retrieval setup, including GLACIER/RR8/fragment features and source-disjoint/scaffold holdout.  Measure parent similarity, reachable true products under the existing fixed rule grammar, and false analog promotion.  This could improve both reranking and class-3 generation, unlike a generic score tweak.

**Go gate:** no LB run unless it improves parent choice and downstream candidate truth rank on the same held-out queries, without a coverage collapse.  This is not yet established.

### B. Whole-list learned ranking, but only with a production-faithful benchmark

The whole-order LightGBM results (.718 MRR versus .634 RR8 on hardbench) are too large to ignore, but the rail-swap result was essentially tied.  The likely explanation is that the learned model is strong only when it controls the full candidate order, while production uses it only in a constrained rail; or that hardbench still overstates gain.

**Next experiment:** build stock GLACIER features and reproduce the complete candidate/pipeline ordering in a strict OOF benchmark.  Evaluate a learned listwise model only where its features and candidate distribution exactly match production.  Test ablations for popularity, source identity, candidate pool size, and formula-window size.

**Stop gate:** if whole-list gain disappears with true source/scaffold separation or does not alter a realistic production simulation materially, close it without an LB submission.

### C. Multi-view consistency, very narrowly gated

The current scorer averages views but does not use candidate-score stability across repeated scans as direct evidence.  A conservative feature such as mean-minus-uncertainty or per-view rank agreement could be tested **only** on molecules with repeated same-adduct spectra and near-tied top candidates.

This is lower priority because CE-specific fusion has already failed, and an overly global stability rule can reward wrong but confidently biased candidates.  Any test must include view-label permutation and same-formula hard negatives.

### D. Rank-profile probes before choosing recall versus rank work

`kaggle/nn480-probe1` and `kaggle/nn480-probe5` were prepared to measure how public-score mass is distributed at rank 1, ranks 2–5, ranks 6–25, and absent candidates.  These results were not recorded in this snapshot.  They are strategically important:

- If much score mass is in ranks 2–5, focus on near-top isomer reranking.
- If much is in ranks 6–25 or missing, re-open candidate recall/generation research.
- If rank 1 dominates, only very selective top-1 corrections are rational.

Check the live queue/log and `HANDOFF.md` before acting; do not assume these probes completed.

## A prominent idea that was researched carefully and then closed

### Energy-coupled fragment-flow explanation

This was initially the most original fixed-list hypothesis.  The concept was to enumerate candidate-specific fragment atom-mask subgraphs and parent→child cleavage edges, then jointly explain 20/40/60 eV scans with a soft energy/depth fragmentation model.  It differs from the current system’s independent fragment-mass matching and average: it retains atom masks, paths, neutral-loss/bond descriptors, and energy order.  It is scientifically motivated by longitudinal-fragment-profile work and spectral graph representations, but would have been a new combination in this project.

The required controls were good: compare against the same nodes with no edges, shuffle CE labels within molecule, and shuffle candidate graph edges while retaining masses.  However, the actual pilot showed no signal and CE-label shuffling did not hurt.  The present **top-1-vs-top-2 same-formula path reranker is closed**.  Do not resurrect it by merely changing weights.  A radically different use—e.g. constraining de-novo generation from experimentally localized fragments—would be a new project and needs independent justification.

## External research and sources

These sources motivate hypotheses; their reported metrics are not CASMI26 forecasts.

- [CASMI26 competition rules](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules).
- [Host discussion / announcement](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741359) — use the live page for the authoritative eligibility/host statements.
- [Longitudinal Fragment Profiles, Fu et al. (2025)](https://pubmed.ncbi.nlm.nih.gov/40592760/) and [open full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC12330898/) — supports considering fragment intensity trajectories, but does not prove a CASMI gain.
- [mineMS2 (2025)](https://link.springer.com/article/10.1186/s13321-025-01051-y) — represents MS/MS as m/z-difference graphs; conceptual background only.
- [Cross-instrument MS/MS transfer study (2026)](https://zenodo.org/records/22127596) — supports the pilot finding that a single global instrument correction is inadequate because compound×instrument interactions matter.

### Licence/provenance caution

The host discussion reportedly disallows NIST and models trained on NIST.  A later host clarification was noted locally as allowing open data/models with non-commercial terms, but the exact live wording was not independently captured in this research pass.  Therefore: **MARLIN or any CC-BY-NC model is eligibility-unresolved until the team reads and saves the current host answer.**  Never use a model merely because code is on GitHub or a Kaggle dataset says a licence label.

## Pending / potentially stale items

These were active or pending at the snapshot boundary; inspect current logs before relying on them.

- `nn480-v2np20` and `nn480-v2np30`: NP-weight direction tests.
- `nn480-probe1` and `nn480-probe5`: public rank-profile measurement.
- Any work after the 8–9 November ledger update may already be in `HANDOFF.md`, `EXPERIMENTS.md`, `research/RESEARCH_LEDGER_2026-11-08.md`, and `work/*/report*.json`.

## Files that contain reproducible evidence

| Topic | Project locations |
|---|---|
| Live historical state | `HANDOFF.md`, `EXPERIMENTS.md` |
| Full research ledger | `research/RESEARCH_LEDGER_2026-11-08.md` |
| Hardbench ranking | `analysis/hardbench/`, `work/hardbench/*report*.json` |
| Fingerprint twins | `analysis/fptwins/`, `work/fptwins/report.json` |
| Analog site localization | `analysis/siteloc/`, `work/siteloc/report_A.json` |
| External-library audit | `analysis/extlib/`, `work/extlib/gate_report.json` |
| Negative mode | `analysis/negmode/`, `work/negmode/neg_report.json` |
| Chemotaxonomy | `analysis/cooccur/`, `work/cooccur/` |
| Cross-instrument pilot | `analysis/xinst/`, `work/xinst/report_*.json` |
| Fragment-path pilot | `analysis/fragpath/`, `work/fragpath/report.json` |
| Class-3 generation reach | `work/class3/`, generation scripts and logs noted in `HANDOFF.md` |

## What this research pass did

This pass read the supplied multi-model chat transcripts as leads—not as authoritative results—then cross-checked them against the local handoff, experiment log, analysis artifacts, code structure, competition material, and current literature.  It examined candidate coverage, same-formula ambiguity, neural/scorer history, external libraries, licences/provenance, collision-energy information, cross-instrument matching, analog retrieval, and de-novo generation reach.  It also coordinated independent audits/research threads whose results are incorporated above.

It **did not** modify project code, alter notebooks, submit to Kaggle, or run a new competition experiment.  This Markdown file is the only artifact produced by this documentation request.

## Instructions for the next researcher or AI

1. Start with the ledger and latest `HANDOFF.md`; this brief is a dated map, not live state.
2. Separate a hypothesis from a result in every update.  Record sample size, split, candidate construction, comparison baseline, CI, and whether an LB test occurred.
3. Do not repeat closed ideas by tuning weights: synthetic GLACIER training, external extlib rerank, set-level chemotaxonomy, fixed-list site localization, CE independent averaging, fragment-path reranking, and cross-instrument score transfer are closed in their tested forms.
4. Prioritize an experiment that can affect a substantial portion of rank-1/2 same-formula decisions: production-faithful whole-list ranking or improved analog-parent ranking are the current rational directions.
5. Treat public-LB movement smaller than ~.01 as an observation requiring replication, not a breakthrough.
6. Preserve data provenance and the competition rules.  Do not use NIST-derived data/models, ambiguous external spectra, or non-commercial weights until eligibility is verified.

## Bottom line

There is no verified magic model or public notebook being missed.  The project has already eliminated many attractive but low-value paths.  The most defensible remaining opportunity is to improve **which structurally relevant analog parent is retrieved and how a production-faithful full candidate list is ordered**, then use narrowly controlled generation only where that parent evidence gives real reach.  The rank-profile probes should determine whether this should focus on ranks 2–5 or candidate recall.  Any claimed breakthrough needs to survive same-formula, scaffold/source-disjoint validation before it earns an LB submission.
