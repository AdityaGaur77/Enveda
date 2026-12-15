# CASMI26 research notes (DeepSeek subagent, 2026-11-29)

## What is already deployed (context for everything below)
`kaggle/a511-nist` = junlaii v35 (VT kmax 1, dual-neural, dual-mode mass sync, adduct-aware
ExtLib) + NIST rows removed = 0.511. VT merge is in cell 53: `vt_core.merge(L, d, VT_RULE)`,
`VT_RULE = dict(mode='score', c=1.0, c1=1.5, kmax=1, ...)`. Per molecule the pipeline already
computes a full FPNet z-vector (`probe_core2.molecule_logits` -> `z_avg (nbits,)`, 10,226 bits,
dual model 0.5*(zs+z m) * 1.5) before it needs it for VT rows. That vector is the input a
fingerprint->structure decoder wants.

## Measured here (own work, read-only on data/)
`precursor_consistency.py`: on 656k train rows (6 row groups, all libs), 43.5% of `[M+H]+`
spectra carry a peak > precursor + 0.5 Da, yet `|precursor_error_ppm|` for those rows is
p50 0.86 / p90 2.41. So the heavy peaks are noise/adducts, not in-source fragments, and the
recorded precursor IS the molecular ion. A "repair the precursor from the heaviest peak"
channel is dead on construction — it agrees with HANDOFF's "not a physical rule" verdict,
now with the ppm distribution as evidence. Do not spend a slot on it.

## 2026-11-29 follow-up

**MS2Forge is not runnable.** README on `main` now says checkpoints are
"temporarily unavailable"; the Google Drive link is gone, and every script
indexes `${MS2FORGE_ASSETS}` (pretrained encoder + FragHub parquet + optimizer
states), none of which is in the repo. Code is MIT, no compiled extension on the
inference path, but `environment.yml` pins cp39-linux wheels for
`torch_scatter`/`torch_sparse`/`torch_cluster` against a 3.10/3.11 Kaggle image.
Details + fallbacks in `ms2forge_feasibility.md`. Verdict: NO-GO, revisit in 2-4
weeks; FRIGID or MS-BART meanwhile.

**Formula crane measured** (`formula_crane.py`, 5,000 random train rows):
4,144 rows in CHNOPS+Cl scope; recall 78.0% at 3 ppm (86.0 at 5, 88.9 at 10);
median 6 candidate formulas; hybrid ranker rank-1 70.7%, top-5 96.2%, top-10
99.2%. Recall is capped by precursor accuracy (p90 4.4 ppm vs the structure),
not by the adduct maths, and collapses above 500 Da (recall 51%, rank-1 47%,
median 48 candidates). A formula crane is a *prerequisite* for any
formula-conditioned generator, not a shortcut around one.

## Evidence table (all public, no NIST)
| asset | what it gives | licence | number |
|---|---|---|---|
| MS2Forge (`github.com/huaqiyao/MS2forge`, JACS Au 2026-11-23, weights on Google Drive) | formula-conditioned BFN generator + EvidenceRank reranker | MIT code | top-1 24.1% MassSpecGym, **15.5% / top-10 22.8% on CASMI 2012-22 targets absent from every training source** |
| FRIGID (Zenodo 19685145) | formula-conditioned generator | public | MSG top-1 11.9% base / 18.3% reported |
| MS-BART (`OpenDFM/MS-BART`, Figshare 30393544) | spectrum->SELFIES, or **fingerprint->SELFIES decoder** | MIT | 1.07% from MIST FP, **47.56% top-1 from a gold 4096-bit FP** |
| MIST+MolForge (`harrylaucngd/MIST-MolForge`) | FP->SMILES decoder | — | 10.73% corrected; the 31.75% headline was a **batched-attention bug**. Any decode number must be reproduced at batch=1 |
| `heliosli/casmi26-denovo-v3` (Kaggle dataset, 161 MB) | decoder matched to the competition's own 10,226-bit FPNet logits + formula -> SMILES | card says "Private working dataset" — verify before use | author's own notebooks sit at 0.481-0.498 |
| DiffMS (`coleygroup/DiffMS`) | diffusion generator | MIT | 2.3% MSG — too weak |
| MADGEN (`HassounLab/MADGEN`) | scaffold retriever + generator | MIT | 4.6% with predicted scaffold **vs 49.0% with an oracle scaffold** (NIST23) = scaffold knowledge is worth 10x |
| MolForge (`knu-lcbc/MolForge`) | FP->SMILES, checkpoints on Drive | see repo | needs 4096-bit Morgan r2, not our bits |

Community numbers worth trusting more than any offline panel:
* generation reaches structures but not rank 1: "correct structures generated for 100/130
  database-absent molecules but only 7/130 at rank 1" (cubres/enveda-casmi-2026 README,
  quoting a public discussion; provenance unverified).
* MS2Forge's own ablation says the same thing: EvidenceRank lifts top-1 18.4 -> 24.1 while
  top-10 only moves 29.4 -> 32.1, i.e. the correct structure is usually *sampled* and then
  mis-ranked.
* validation: removing only the molecule from the pool is too easy (COCONUT nearest-neighbour
  Tanimoto median ~0.81) and "novel molecule" simulations overstate reach ~3x — so class-3
  panels must drop the whole neighbourhood (Tanimoto > 0.7) or the whole scaffold family.
* masked single-guess probes (Antriksh Arya) measure rank-1 head-to-head on the hidden test
  itself (engine2 3 correct vs E006 13 on disagreements); this is the only judge that has
  never lied in this competition.
